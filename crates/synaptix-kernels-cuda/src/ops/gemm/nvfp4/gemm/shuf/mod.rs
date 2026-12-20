use std::sync::{Arc, OnceLock};

use cudarc::driver::sys::CUfunction_attribute_enum;
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, CudaViewMut, LaunchConfig, PushKernelArg,
};
use half::f16;
use parking_lot::Mutex;
use synaptix_core::error::{Result, SynaptixError};


use crate::runtime::compile::{compile_module_req, load_fn};

pub struct Nvfp4MmaGemmShufKernels {
    _module: Arc<CudaModule>,
    w4: CudaFunction,
    w8: CudaFunction,
    n8_w2: CudaFunction,
    n8_w4: CudaFunction,
    n8_w8: CudaFunction,
    n16_w2: CudaFunction,
    n16_w4: CudaFunction,
    n16_w8: CudaFunction,
    num_sms: u32,

    d_2x2: CudaFunction,
    d_4x2: CudaFunction,
    d_4x4: CudaFunction,
    d_8x4: CudaFunction,
    d_4x8: CudaFunction,

    r_4x4_m2n2: CudaFunction,
    r_4x2_m2n4: CudaFunction,
    r_2x2_m2n2: CudaFunction,
    r_2x2_m4n4: CudaFunction,
    r_4x2_m2n8: CudaFunction,
    r_2x2_m4n8: CudaFunction,
    r_2x2_m4n8_grouped: CudaFunction,
}

static CACHE: OnceLock<Mutex<Vec<(usize, Arc<Nvfp4MmaGemmShufKernels>)>>> = OnceLock::new();
static CACHE_BF16: OnceLock<Mutex<Vec<(usize, Arc<Nvfp4MmaGemmShufKernels>)>>> = OnceLock::new();

const SMEM_OPT_IN_BYTES: i32 = 99 * 1024;
const W2_M_TILE: u32 = 32;
const W2_THREADS: u32 = 64;
const W4_M_TILE: u32 = 64;
const W4_THREADS: u32 = 128;
const W8_M_TILE: u32 = 128;
const W8_THREADS: u32 = 256;

impl Nvfp4MmaGemmShufKernels {
    pub fn for_context(ctx: &Arc<CudaContext>) -> Result<Arc<Self>> {
        Self::build(ctx, CACHE.get_or_init(|| Mutex::new(Vec::new())), &[], "gemm_nvfp4.cu")
    }

    pub fn for_context_bf16(ctx: &Arc<CudaContext>) -> Result<Arc<Self>> {
        Self::build(
            ctx,
            CACHE_BF16.get_or_init(|| Mutex::new(Vec::new())),
            &["-DSYN_OUT_BF16"],
            "gemm_nvfp4_bf16.cu",
        )
    }

    fn build(
        ctx: &Arc<CudaContext>,
        cache: &Mutex<Vec<(usize, Arc<Nvfp4MmaGemmShufKernels>)>>,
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
        let src = concat!(include_str!("../mma_shuf.cu"), "\n", include_str!("../tma_core.cuh"), "\n", include_str!("../tma_persistent.cu"));
        let module = compile_module_req(ctx, src, name, opts, crate::runtime::caps::Feature::Fp4Mma)?;
        let w4 = load_fn(&module, "nvfp4_mma_gemm_shuf_f16_w4")?;
        let w8 = load_fn(&module, "nvfp4_mma_gemm_shuf_f16_w8")?;
        let n8_w2 = load_fn(&module, "nvfp4_mma_gemm_shuf_n8_f16_w2")?;
        let n8_w4 = load_fn(&module, "nvfp4_mma_gemm_shuf_n8_f16_w4")?;
        let n8_w8 = load_fn(&module, "nvfp4_mma_gemm_shuf_n8_f16_w8")?;
        let n16_w2 = load_fn(&module, "nvfp4_mma_gemm_shuf_n16_f16_w2")?;
        let n16_w4 = load_fn(&module, "nvfp4_mma_gemm_shuf_n16_f16_w4")?;
        let n16_w8 = load_fn(&module, "nvfp4_mma_gemm_shuf_n16_f16_w8")?;
        let num_sms = crate::ops::gemm::nvfp4::query_sm_count(ctx)?;
        let d_2x2 = load_fn(&module, "nvfp4_mma_gemm_shuf_2d_f16_2x2")?;
        let d_4x2 = load_fn(&module, "nvfp4_mma_gemm_shuf_2d_f16_4x2")?;
        let d_4x4 = load_fn(&module, "nvfp4_mma_gemm_shuf_2d_f16_4x4")?;
        let d_8x4 = load_fn(&module, "nvfp4_mma_gemm_shuf_2d_f16_8x4")?;
        let d_4x8 = load_fn(&module, "nvfp4_mma_gemm_shuf_2d_f16_4x8")?;
        let r_4x4_m2n2 = load_fn(&module, "nvfp4_mma_gemm_shuf_2dr_f16_4x4_m2n2")?;
        let r_4x2_m2n4 = load_fn(&module, "nvfp4_mma_gemm_shuf_2dr_f16_4x2_m2n4")?;
        let r_2x2_m2n2 = load_fn(&module, "nvfp4_mma_gemm_shuf_2dr_f16_2x2_m2n2")?;
        let r_2x2_m4n4 = load_fn(&module, "nvfp4_mma_gemm_shuf_2dr_f16_2x2_m4n4")?;
        let r_4x2_m2n8 = load_fn(&module, "nvfp4_mma_gemm_shuf_2dr_f16_4x2_m2n8")?;
        let r_2x2_m4n8 = load_fn(&module, "nvfp4_mma_gemm_shuf_2dr_f16_2x2_m4n8")?;
        let r_2x2_m4n8_grouped = load_fn(&module, "nvfp4_mma_gemm_shuf_2dr_f16_2x2_m4n8_grouped")?;
        for f in [
            &w4,
            &w8,
            &n8_w2,
            &n8_w4,
            &n8_w8,
            &n16_w2,
            &n16_w4,
            &n16_w8,
            &d_2x2,
            &d_4x2,
            &d_4x4,
            &d_8x4,
            &d_4x8,
            &r_4x4_m2n2,
            &r_4x2_m2n4,
            &r_2x2_m2n2,
            &r_2x2_m4n4,
            &r_4x2_m2n8,
            &r_2x2_m4n8,
        ] {
            f.set_attribute(
                CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                SMEM_OPT_IN_BYTES,
            )
            .map_err(|e| {
                SynaptixError::Cuda(format!("set_attribute nvfp4_mma_gemm_shuf shared: {e:?}"))
            })?;
        }
        let new = Arc::new(Self {
            w4,
            w8,
            n8_w2,
            n8_w4,
            n8_w8,
            n16_w2,
            n16_w4,
            n16_w8,
            num_sms,
            d_2x2,
            d_4x2,
            d_4x4,
            d_8x4,
            d_4x8,
            r_4x4_m2n2,
            r_4x2_m2n4,
            r_2x2_m2n2,
            r_2x2_m4n4,
            r_4x2_m2n8,
            r_2x2_m4n8,
            r_2x2_m4n8_grouped,
            _module: module,
        });
        cache.lock().push((key, new.clone()));
        Ok(new)
    }
}

pub(crate) fn sf_inner_dim(k: u32) -> u32 {
    k.div_ceil(64) * 4
}

pub fn nvfp4_mma_gemm_shuf_f16(
    kernels: &Nvfp4MmaGemmShufKernels,
    stream: &Arc<CudaStream>,
    packed_w_shuf: &CudaSlice<u8>,
    scales_w: &CudaSlice<u8>,
    packed_x: &CudaSlice<u8>,
    scales_x: &CudaSlice<u8>,
    out: &mut CudaSlice<f16>,
    n: u32,
    k: u32,
    batch: u32,
) -> Result<()> {
    let mut ov = out.as_view_mut();
    nvfp4_mma_gemm_shuf_f16_view(
        kernels,
        stream,
        packed_w_shuf,
        scales_w,
        packed_x,
        scales_x,
        &mut ov,
        n,
        k,
        batch,
    )
}

pub fn nvfp4_mma_gemm_shuf_f16_view(
    kernels: &Nvfp4MmaGemmShufKernels,
    stream: &Arc<CudaStream>,
    packed_w_shuf: &CudaSlice<u8>,
    scales_w: &CudaSlice<u8>,
    packed_x: &CudaSlice<u8>,
    scales_x: &CudaSlice<u8>,
    out: &mut CudaViewMut<f16>,
    n: u32,
    k: u32,
    batch: u32,
) -> Result<()> {
    nvfp4_mma_gemm_shuf_f16_view_scaled(
        kernels, stream, packed_w_shuf, scales_w, packed_x, scales_x, out, n, k, batch, 1.0, 0,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn nvfp4_mma_gemm_shuf_f16_view_scaled(
    kernels: &Nvfp4MmaGemmShufKernels,
    stream: &Arc<CudaStream>,
    packed_w_shuf: &CudaSlice<u8>,
    scales_w: &CudaSlice<u8>,
    packed_x: &CudaSlice<u8>,
    scales_x: &CudaSlice<u8>,
    out: &mut CudaViewMut<f16>,
    n: u32,
    k: u32,
    batch: u32,
    global_scale: f32,
    row_scale_ptr: u64,
) -> Result<()> {
    if k % 64 != 0 {
        return Err(SynaptixError::Cuda(format!(
            "nvfp4_mma_gemm_shuf_f16: K={k} must be multiple of 64"
        )));
    }
    if batch == 0 {
        return Ok(());
    }
    let (kfn, threads, m_tile) = if n % W8_M_TILE == 0 {
        (&kernels.w8, W8_THREADS, W8_M_TILE)
    } else if n % W4_M_TILE == 0 {
        (&kernels.w4, W4_THREADS, W4_M_TILE)
    } else {
        return Err(SynaptixError::Cuda(format!(
            "nvfp4_mma_gemm_shuf_f16: N={n} must be multiple of 64"
        )));
    };
    let sf_inner_w = sf_inner_dim(k);
    let sf_inner_x = sf_inner_dim(k);
    let smem_bytes = (k / 2) as u32;
    let cfg = LaunchConfig {
        grid_dim: (n / m_tile, batch, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: smem_bytes,
    };
    let mut b = stream.launch_builder(kfn);
    b.arg(packed_w_shuf)
        .arg(scales_w)
        .arg(packed_x)
        .arg(scales_x)
        .arg(&mut *out)
        .arg(&n)
        .arg(&k)
        .arg(&sf_inner_w)
        .arg(&sf_inner_x)
        .arg(&global_scale)
        .arg(&row_scale_ptr);
    unsafe {
        b.launch(cfg)
            .map_err(|e| SynaptixError::Cuda(format!("launch nvfp4_mma_gemm_shuf: {e:?}")))?;
    }
    Ok(())
}

pub fn nvfp4_mma_gemm_shuf_n8_f16(
    kernels: &Nvfp4MmaGemmShufKernels,
    stream: &Arc<CudaStream>,
    packed_w_shuf: &CudaSlice<u8>,
    scales_w: &CudaSlice<u8>,
    packed_x: &CudaSlice<u8>,
    scales_x: &CudaSlice<u8>,
    out: &mut CudaSlice<f16>,
    n: u32,
    k: u32,
    batch: u32,
) -> Result<()> {
    let mut ov = out.as_view_mut();
    nvfp4_mma_gemm_shuf_n8_f16_view(
        kernels,
        stream,
        packed_w_shuf,
        scales_w,
        packed_x,
        scales_x,
        &mut ov,
        n,
        k,
        batch,
    )
}

pub fn nvfp4_mma_gemm_shuf_n8_f16_view(
    kernels: &Nvfp4MmaGemmShufKernels,
    stream: &Arc<CudaStream>,
    packed_w_shuf: &CudaSlice<u8>,
    scales_w: &CudaSlice<u8>,
    packed_x: &CudaSlice<u8>,
    scales_x: &CudaSlice<u8>,
    out: &mut CudaViewMut<f16>,
    n: u32,
    k: u32,
    batch: u32,
) -> Result<()> {
    nvfp4_mma_gemm_shuf_n8_f16_view_scaled(
        kernels, stream, packed_w_shuf, scales_w, packed_x, scales_x, out, n, k, batch, 1.0, 0,
    )
}

#[allow(clippy::too_many_arguments)]
fn launch_mma_gemm_shuf_nm_f16_view_scaled(
    k_w2: &CudaFunction,
    k_w4: &CudaFunction,
    k_w8: &CudaFunction,
    num_sms: u32,
    n_tile: u32,
    tag: &str,
    stream: &Arc<CudaStream>,
    packed_w_shuf: &CudaSlice<u8>,
    scales_w: &CudaSlice<u8>,
    packed_x: &CudaSlice<u8>,
    scales_x: &CudaSlice<u8>,
    out: &mut CudaViewMut<f16>,
    n: u32,
    k: u32,
    m_valid: u32,
    global_scale: f32,
    row_scale_ptr: u64,
) -> Result<()> {
    if k % 64 != 0 {
        return Err(SynaptixError::Cuda(format!(
            "nvfp4_mma_gemm_shuf_{tag}_f16: K={k} must be multiple of 64"
        )));
    }
    if m_valid == 0 {
        return Ok(());
    }
    let m_tiles = m_valid.div_ceil(n_tile);
    let (kfn, threads, m_tile) = if n % W2_M_TILE == 0 && (n / W8_M_TILE) * m_tiles < num_sms * 2 {
        (k_w2, W2_THREADS, W2_M_TILE)
    } else if n % W8_M_TILE == 0 {
        (k_w8, W8_THREADS, W8_M_TILE)
    } else if n % W4_M_TILE == 0 {
        (k_w4, W4_THREADS, W4_M_TILE)
    } else if n % W2_M_TILE == 0 {
        (k_w2, W2_THREADS, W2_M_TILE)
    } else {
        return Err(SynaptixError::Cuda(format!(
            "nvfp4_mma_gemm_shuf_{tag}_f16: N={n} must be multiple of 32"
        )));
    };
    let sf_inner_w = sf_inner_dim(k);
    let sf_inner_x = sf_inner_dim(k);
    let cfg = LaunchConfig {
        grid_dim: (n / m_tile, m_tiles, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut b = stream.launch_builder(kfn);
    b.arg(packed_w_shuf)
        .arg(scales_w)
        .arg(packed_x)
        .arg(scales_x)
        .arg(&mut *out)
        .arg(&n)
        .arg(&k)
        .arg(&sf_inner_w)
        .arg(&sf_inner_x)
        .arg(&m_valid)
        .arg(&global_scale)
        .arg(&row_scale_ptr);
    unsafe {
        b.launch(cfg)
            .map_err(|e| SynaptixError::Cuda(format!("launch nvfp4_mma_gemm_shuf_{tag}: {e:?}")))?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn nvfp4_mma_gemm_shuf_n8_f16_view_scaled(
    kernels: &Nvfp4MmaGemmShufKernels,
    stream: &Arc<CudaStream>,
    packed_w_shuf: &CudaSlice<u8>,
    scales_w: &CudaSlice<u8>,
    packed_x: &CudaSlice<u8>,
    scales_x: &CudaSlice<u8>,
    out: &mut CudaViewMut<f16>,
    n: u32,
    k: u32,
    m_valid: u32,
    global_scale: f32,
    row_scale_ptr: u64,
) -> Result<()> {
    launch_mma_gemm_shuf_nm_f16_view_scaled(
        &kernels.n8_w2,
        &kernels.n8_w4,
        &kernels.n8_w8,
        kernels.num_sms,
        8,
        "n8",
        stream,
        packed_w_shuf,
        scales_w,
        packed_x,
        scales_x,
        out,
        n,
        k,
        m_valid,
        global_scale,
        row_scale_ptr,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn nvfp4_mma_gemm_shuf_n16_f16_view_scaled(
    kernels: &Nvfp4MmaGemmShufKernels,
    stream: &Arc<CudaStream>,
    packed_w_shuf: &CudaSlice<u8>,
    scales_w: &CudaSlice<u8>,
    packed_x: &CudaSlice<u8>,
    scales_x: &CudaSlice<u8>,
    out: &mut CudaViewMut<f16>,
    n: u32,
    k: u32,
    m_valid: u32,
    global_scale: f32,
    row_scale_ptr: u64,
) -> Result<()> {
    launch_mma_gemm_shuf_nm_f16_view_scaled(
        &kernels.n16_w2,
        &kernels.n16_w4,
        &kernels.n16_w8,
        kernels.num_sms,
        16,
        "n16",
        stream,
        packed_w_shuf,
        scales_w,
        packed_x,
        scales_x,
        out,
        n,
        k,
        m_valid,
        global_scale,
        row_scale_ptr,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn nvfp4_mma_gemm_shuf_2dr_grouped_view(
    kernels: &Nvfp4MmaGemmShufKernels,
    stream: &Arc<CudaStream>,
    table: &CudaSlice<u64>,
    packed_x: &CudaSlice<u8>,
    scales_x: &CudaSlice<u8>,
    out: &mut CudaViewMut<f16>,
    n: u32,
    k: u32,
    groups: u32,
    max_rows: u32,
) -> Result<()> {
    if k % 64 != 0 || n % 128 != 0 || max_rows % 128 != 0 {
        return Err(SynaptixError::Cuda(format!(
            "nvfp4_mma_gemm_shuf_2dr_grouped: K={k}%64, N={n}%128, rows={max_rows}%128"
        )));
    }
    if groups == 0 || max_rows == 0 {
        return Ok(());
    }
    let cfg = Gemm2drConfig::R_2X2_M4N8;
    let sf_inner_w = sf_inner_dim(k);
    let sf_inner_x = sf_inner_dim(k);
    let launch_cfg = LaunchConfig {
        grid_dim: (n / 128, max_rows / 128, groups),
        block_dim: (cfg.threads(), 1, 1),
        shared_mem_bytes: 0,
    };
    let mut b = stream.launch_builder(&kernels.r_2x2_m4n8_grouped);
    b.arg(table)
        .arg(packed_x)
        .arg(scales_x)
        .arg(&mut *out)
        .arg(&n)
        .arg(&k)
        .arg(&sf_inner_w)
        .arg(&sf_inner_x)
        .arg(&groups);
    unsafe {
        b.launch(launch_cfg)
            .map_err(|e| SynaptixError::Cuda(format!("launch nvfp4_mma_gemm_shuf_2dr_grouped: {e:?}")))?;
    }
    Ok(())
}

#[derive(Debug, Clone, Copy)]
pub struct Gemm2dConfig {
    pub warps_m: u32,
    pub warps_n: u32,
}

impl Gemm2dConfig {
    pub const D_2X2: Self = Self {
        warps_m: 2,
        warps_n: 2,
    };
    pub const D_4X2: Self = Self {
        warps_m: 4,
        warps_n: 2,
    };
    pub const D_4X4: Self = Self {
        warps_m: 4,
        warps_n: 4,
    };
    pub const D_8X4: Self = Self {
        warps_m: 8,
        warps_n: 4,
    };
    pub const D_4X8: Self = Self {
        warps_m: 4,
        warps_n: 8,
    };

    fn block_m(&self) -> u32 {
        self.warps_m * 16
    }
    fn block_n(&self) -> u32 {
        self.warps_n * 8
    }
    fn threads(&self) -> u32 {
        self.warps_m * self.warps_n * 32
    }
}

fn pick_2d_config(n: u32, batch: u32) -> Option<Gemm2dConfig> {
    let candidates = [
        Gemm2dConfig::D_8X4,
        Gemm2dConfig::D_4X8,
        Gemm2dConfig::D_4X4,
        Gemm2dConfig::D_4X2,
        Gemm2dConfig::D_2X2,
    ];
    candidates
        .into_iter()
        .find(|c| n % c.block_m() == 0 && batch % c.block_n() == 0)
}

pub fn nvfp4_mma_gemm_shuf_2d_f16(
    kernels: &Nvfp4MmaGemmShufKernels,
    stream: &Arc<CudaStream>,
    packed_w_shuf: &CudaSlice<u8>,
    scales_w: &CudaSlice<u8>,
    packed_x: &CudaSlice<u8>,
    scales_x: &CudaSlice<u8>,
    out: &mut CudaSlice<f16>,
    n: u32,
    k: u32,
    batch: u32,
) -> Result<()> {
    let mut ov = out.as_view_mut();
    nvfp4_mma_gemm_shuf_2d_f16_view(
        kernels,
        stream,
        packed_w_shuf,
        scales_w,
        packed_x,
        scales_x,
        &mut ov,
        n,
        k,
        batch,
    )
}

pub fn nvfp4_mma_gemm_shuf_2d_f16_view(
    kernels: &Nvfp4MmaGemmShufKernels,
    stream: &Arc<CudaStream>,
    packed_w_shuf: &CudaSlice<u8>,
    scales_w: &CudaSlice<u8>,
    packed_x: &CudaSlice<u8>,
    scales_x: &CudaSlice<u8>,
    out: &mut CudaViewMut<f16>,
    n: u32,
    k: u32,
    batch: u32,
) -> Result<()> {
    nvfp4_mma_gemm_shuf_2d_f16_view_scaled(
        kernels, stream, packed_w_shuf, scales_w, packed_x, scales_x, out, n, k, batch, batch, 1.0, 0,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn nvfp4_mma_gemm_shuf_2d_f16_view_scaled(
    kernels: &Nvfp4MmaGemmShufKernels,
    stream: &Arc<CudaStream>,
    packed_w_shuf: &CudaSlice<u8>,
    scales_w: &CudaSlice<u8>,
    packed_x: &CudaSlice<u8>,
    scales_x: &CudaSlice<u8>,
    out: &mut CudaViewMut<f16>,
    n: u32,
    k: u32,
    batch: u32,
    m_valid: u32,
    global_scale: f32,
    row_scale_ptr: u64,
) -> Result<()> {
    if k % 64 != 0 {
        return Err(SynaptixError::Cuda(format!(
            "nvfp4_mma_gemm_shuf_2d_f16: K={k} must be multiple of 64"
        )));
    }
    if batch == 0 {
        return Ok(());
    }
    let cfg = pick_2d_config(n, batch).ok_or_else(|| {
        SynaptixError::Cuda(format!(
            "nvfp4_mma_gemm_shuf_2d_f16: no 2d config for N={n}, batch={batch}"
        ))
    })?;
    nvfp4_mma_gemm_shuf_2d_f16_with_cfg_view_scaled(
        kernels,
        stream,
        packed_w_shuf,
        scales_w,
        packed_x,
        scales_x,
        out,
        n,
        k,
        batch,
        m_valid,
        global_scale,
        row_scale_ptr,
        cfg,
    )
}

pub fn nvfp4_mma_gemm_shuf_2d_f16_with_cfg(
    kernels: &Nvfp4MmaGemmShufKernels,
    stream: &Arc<CudaStream>,
    packed_w_shuf: &CudaSlice<u8>,
    scales_w: &CudaSlice<u8>,
    packed_x: &CudaSlice<u8>,
    scales_x: &CudaSlice<u8>,
    out: &mut CudaSlice<f16>,
    n: u32,
    k: u32,
    batch: u32,
    cfg: Gemm2dConfig,
) -> Result<()> {
    let mut ov = out.as_view_mut();
    nvfp4_mma_gemm_shuf_2d_f16_with_cfg_view(
        kernels,
        stream,
        packed_w_shuf,
        scales_w,
        packed_x,
        scales_x,
        &mut ov,
        n,
        k,
        batch,
        cfg,
    )
}

pub fn nvfp4_mma_gemm_shuf_2d_f16_with_cfg_view(
    kernels: &Nvfp4MmaGemmShufKernels,
    stream: &Arc<CudaStream>,
    packed_w_shuf: &CudaSlice<u8>,
    scales_w: &CudaSlice<u8>,
    packed_x: &CudaSlice<u8>,
    scales_x: &CudaSlice<u8>,
    out: &mut CudaViewMut<f16>,
    n: u32,
    k: u32,
    batch: u32,
    cfg: Gemm2dConfig,
) -> Result<()> {
    nvfp4_mma_gemm_shuf_2d_f16_with_cfg_view_scaled(
        kernels, stream, packed_w_shuf, scales_w, packed_x, scales_x, out, n, k, batch, batch, 1.0, 0, cfg,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn nvfp4_mma_gemm_shuf_2d_f16_with_cfg_view_scaled(
    kernels: &Nvfp4MmaGemmShufKernels,
    stream: &Arc<CudaStream>,
    packed_w_shuf: &CudaSlice<u8>,
    scales_w: &CudaSlice<u8>,
    packed_x: &CudaSlice<u8>,
    scales_x: &CudaSlice<u8>,
    out: &mut CudaViewMut<f16>,
    n: u32,
    k: u32,
    batch: u32,
    m_valid: u32,
    global_scale: f32,
    row_scale_ptr: u64,
    cfg: Gemm2dConfig,
) -> Result<()> {
    if k % 64 != 0 {
        return Err(SynaptixError::Cuda(format!(
            "nvfp4_mma_gemm_shuf_2d_f16: K={k} must be multiple of 64"
        )));
    }
    if n % cfg.block_m() != 0 || batch % cfg.block_n() != 0 {
        return Err(SynaptixError::Cuda(format!(
            "nvfp4_mma_gemm_shuf_2d_f16: N={n}/{}_m or batch={batch}/{}_n misaligned",
            cfg.block_m(),
            cfg.block_n()
        )));
    }
    let kfn = match (cfg.warps_m, cfg.warps_n) {
        (2, 2) => &kernels.d_2x2,
        (4, 2) => &kernels.d_4x2,
        (4, 4) => &kernels.d_4x4,
        (8, 4) => &kernels.d_8x4,
        (4, 8) => &kernels.d_4x8,
        _ => {
            return Err(SynaptixError::Cuda(format!(
                "nvfp4_mma_gemm_shuf_2d_f16: unsupported cfg {cfg:?}"
            )))
        }
    };
    let sf_inner_w = sf_inner_dim(k);
    let sf_inner_x = sf_inner_dim(k);
    let launch_cfg = LaunchConfig {
        grid_dim: (n / cfg.block_m(), batch / cfg.block_n(), 1),
        block_dim: (cfg.threads(), 1, 1),
        shared_mem_bytes: 0,
    };
    let mut b = stream.launch_builder(kfn);
    b.arg(packed_w_shuf)
        .arg(scales_w)
        .arg(packed_x)
        .arg(scales_x)
        .arg(&mut *out)
        .arg(&n)
        .arg(&k)
        .arg(&sf_inner_w)
        .arg(&sf_inner_x)
        .arg(&m_valid)
        .arg(&global_scale)
        .arg(&row_scale_ptr);
    unsafe {
        b.launch(launch_cfg)
            .map_err(|e| SynaptixError::Cuda(format!("launch nvfp4_mma_gemm_shuf_2d: {e:?}")))?;
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gemm2drConfig {
    pub warps_m: u32,
    pub warps_n: u32,
    pub mu: u32,
    pub nu: u32,
}

impl Gemm2drConfig {
    pub const R_4X4_M2N2: Self = Self {
        warps_m: 4,
        warps_n: 4,
        mu: 2,
        nu: 2,
    };
    pub const R_4X4_M2N4: Self = Self {
        warps_m: 4,
        warps_n: 4,
        mu: 2,
        nu: 4,
    };
    pub const R_4X2_M2N4: Self = Self {
        warps_m: 4,
        warps_n: 2,
        mu: 2,
        nu: 4,
    };
    pub const R_2X2_M2N2: Self = Self {
        warps_m: 2,
        warps_n: 2,
        mu: 2,
        nu: 2,
    };
    pub const R_2X2_M4N4: Self = Self {
        warps_m: 2,
        warps_n: 2,
        mu: 4,
        nu: 4,
    };
    pub const R_4X2_M2N8: Self = Self {
        warps_m: 4,
        warps_n: 2,
        mu: 2,
        nu: 8,
    };
    pub const R_2X2_M4N8: Self = Self {
        warps_m: 2,
        warps_n: 2,
        mu: 4,
        nu: 8,
    };

    fn block_m(&self) -> u32 {
        self.warps_m * self.mu * 16
    }
    fn block_n(&self) -> u32 {
        self.warps_n * self.nu * 8
    }
    fn threads(&self) -> u32 {
        self.warps_m * self.warps_n * 32
    }
}

pub fn nvfp4_mma_gemm_shuf_2dr_f16(
    kernels: &Nvfp4MmaGemmShufKernels,
    stream: &Arc<CudaStream>,
    packed_w_shuf: &CudaSlice<u8>,
    scales_w: &CudaSlice<u8>,
    packed_x: &CudaSlice<u8>,
    scales_x: &CudaSlice<u8>,
    out: &mut CudaSlice<f16>,
    n: u32,
    k: u32,
    batch: u32,
) -> Result<()> {
    let mut ov = out.as_view_mut();
    nvfp4_mma_gemm_shuf_2dr_f16_view(
        kernels,
        stream,
        packed_w_shuf,
        scales_w,
        packed_x,
        scales_x,
        &mut ov,
        n,
        k,
        batch,
    )
}

pub fn nvfp4_mma_gemm_shuf_2dr_f16_view(
    kernels: &Nvfp4MmaGemmShufKernels,
    stream: &Arc<CudaStream>,
    packed_w_shuf: &CudaSlice<u8>,
    scales_w: &CudaSlice<u8>,
    packed_x: &CudaSlice<u8>,
    scales_x: &CudaSlice<u8>,
    out: &mut CudaViewMut<f16>,
    n: u32,
    k: u32,
    batch: u32,
) -> Result<()> {
    nvfp4_mma_gemm_shuf_2dr_f16_view_scaled(
        kernels, stream, packed_w_shuf, scales_w, packed_x, scales_x, out, n, k, batch, batch, 1.0, 0,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn nvfp4_mma_gemm_shuf_2dr_f16_view_scaled(
    kernels: &Nvfp4MmaGemmShufKernels,
    stream: &Arc<CudaStream>,
    packed_w_shuf: &CudaSlice<u8>,
    scales_w: &CudaSlice<u8>,
    packed_x: &CudaSlice<u8>,
    scales_x: &CudaSlice<u8>,
    out: &mut CudaViewMut<f16>,
    n: u32,
    k: u32,
    batch: u32,
    m_valid: u32,
    global_scale: f32,
    row_scale_ptr: u64,
) -> Result<()> {
    if batch == 0 {
        return Ok(());
    }

    let candidates = [
        Gemm2drConfig::R_2X2_M4N8,
        Gemm2drConfig::R_2X2_M4N4,
        Gemm2drConfig::R_4X2_M2N4,
        Gemm2drConfig::R_4X4_M2N2,
        Gemm2drConfig::R_2X2_M2N2,
    ];
    let cfg = candidates
        .into_iter()
        .find(|c| n % c.block_m() == 0 && batch % c.block_n() == 0)
        .ok_or_else(|| {
            SynaptixError::Cuda(format!(
                "nvfp4_mma_gemm_shuf_2dr_f16: no config for N={n}, batch={batch}"
            ))
        })?;
    nvfp4_mma_gemm_shuf_2dr_f16_with_cfg_view_scaled(
        kernels,
        stream,
        packed_w_shuf,
        scales_w,
        packed_x,
        scales_x,
        out,
        n,
        k,
        batch,
        m_valid,
        global_scale,
        row_scale_ptr,
        cfg,
    )
}

pub fn nvfp4_mma_gemm_shuf_2dr_f16_with_cfg(
    kernels: &Nvfp4MmaGemmShufKernels,
    stream: &Arc<CudaStream>,
    packed_w_shuf: &CudaSlice<u8>,
    scales_w: &CudaSlice<u8>,
    packed_x: &CudaSlice<u8>,
    scales_x: &CudaSlice<u8>,
    out: &mut CudaSlice<f16>,
    n: u32,
    k: u32,
    batch: u32,
    cfg: Gemm2drConfig,
) -> Result<()> {
    let mut ov = out.as_view_mut();
    nvfp4_mma_gemm_shuf_2dr_f16_with_cfg_view(
        kernels,
        stream,
        packed_w_shuf,
        scales_w,
        packed_x,
        scales_x,
        &mut ov,
        n,
        k,
        batch,
        cfg,
    )
}

pub fn nvfp4_mma_gemm_shuf_2dr_f16_with_cfg_view(
    kernels: &Nvfp4MmaGemmShufKernels,
    stream: &Arc<CudaStream>,
    packed_w_shuf: &CudaSlice<u8>,
    scales_w: &CudaSlice<u8>,
    packed_x: &CudaSlice<u8>,
    scales_x: &CudaSlice<u8>,
    out: &mut CudaViewMut<f16>,
    n: u32,
    k: u32,
    batch: u32,
    cfg: Gemm2drConfig,
) -> Result<()> {
    nvfp4_mma_gemm_shuf_2dr_f16_with_cfg_view_scaled(
        kernels, stream, packed_w_shuf, scales_w, packed_x, scales_x, out, n, k, batch, batch, 1.0, 0, cfg,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn nvfp4_mma_gemm_shuf_2dr_f16_with_cfg_view_scaled(
    kernels: &Nvfp4MmaGemmShufKernels,
    stream: &Arc<CudaStream>,
    packed_w_shuf: &CudaSlice<u8>,
    scales_w: &CudaSlice<u8>,
    packed_x: &CudaSlice<u8>,
    scales_x: &CudaSlice<u8>,
    out: &mut CudaViewMut<f16>,
    n: u32,
    k: u32,
    batch: u32,
    m_valid: u32,
    global_scale: f32,
    row_scale_ptr: u64,
    cfg: Gemm2drConfig,
) -> Result<()> {
    if k % 64 != 0 {
        return Err(SynaptixError::Cuda(format!(
            "nvfp4_mma_gemm_shuf_2dr_f16: K={k} must be multiple of 64"
        )));
    }
    if n % cfg.block_m() != 0 || batch % cfg.block_n() != 0 {
        return Err(SynaptixError::Cuda(format!(
            "nvfp4_mma_gemm_shuf_2dr_f16: N={n}/{} or batch={batch}/{} misaligned",
            cfg.block_m(),
            cfg.block_n()
        )));
    }
    let kfn = match (cfg.warps_m, cfg.warps_n, cfg.mu, cfg.nu) {
        (4, 4, 2, 2) => &kernels.r_4x4_m2n2,
        (4, 2, 2, 4) => &kernels.r_4x2_m2n4,
        (2, 2, 2, 2) => &kernels.r_2x2_m2n2,
        (2, 2, 4, 4) => &kernels.r_2x2_m4n4,
        (4, 2, 2, 8) => &kernels.r_4x2_m2n8,
        (2, 2, 4, 8) => &kernels.r_2x2_m4n8,
        _ => {
            return Err(SynaptixError::Cuda(format!(
                "nvfp4_mma_gemm_shuf_2dr_f16: unsupported cfg {cfg:?}"
            )))
        }
    };
    let sf_inner_w = sf_inner_dim(k);
    let sf_inner_x = sf_inner_dim(k);
    let launch_cfg = LaunchConfig {
        grid_dim: (n / cfg.block_m(), batch / cfg.block_n(), 1),
        block_dim: (cfg.threads(), 1, 1),
        shared_mem_bytes: 0,
    };
    let mut b = stream.launch_builder(kfn);
    b.arg(packed_w_shuf)
        .arg(scales_w)
        .arg(packed_x)
        .arg(scales_x)
        .arg(&mut *out)
        .arg(&n)
        .arg(&k)
        .arg(&sf_inner_w)
        .arg(&sf_inner_x)
        .arg(&m_valid)
        .arg(&global_scale)
        .arg(&row_scale_ptr);
    unsafe {
        b.launch(launch_cfg)
            .map_err(|e| SynaptixError::Cuda(format!("launch nvfp4_mma_gemm_shuf_2dr: {e:?}")))?;
    }
    Ok(())
}
