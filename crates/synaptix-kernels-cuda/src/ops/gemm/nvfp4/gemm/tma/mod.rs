use super::shuf::sf_inner_dim;
use std::sync::{Arc, OnceLock};

use cudarc::driver::sys::CUfunction_attribute_enum;
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, CudaViewMut,
    DevicePtr, LaunchConfig, PushKernelArg,
};
use half::f16;
use parking_lot::Mutex;
use synaptix_core::error::{Result, SynaptixError};

use cudarc::driver::sys::CUtensorMapSwizzle;

use crate::runtime::compile::{compile_module_req, load_fn};
use crate::runtime::tma::{make_tma_desc_2d_u8_swz, make_tma_desc_3d_u8, TmaDesc};

type DescKey = (u64, u32, u32, u32, u32, u32, u64, u64);
static DESC_CACHE: OnceLock<Mutex<std::collections::HashMap<DescKey, Arc<TmaDesc>>>> =
    OnceLock::new();

pub fn clear_desc_cache() -> usize {
    match DESC_CACHE.get() {
        Some(c) => {

            let Some(mut g) = c.try_lock() else { return 0 };
            let n = g.len();
            g.clear();
            n
        }
        None => 0,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn cached_desc_2d(
    stream: &Arc<CudaStream>,
    ptr: u64,
    rows: u32,
    cols_bytes: u32,
    box_rows: u32,
    box_cols_bytes: u32,
    swz: CUtensorMapSwizzle,
) -> Result<Arc<TmaDesc>> {
    let key = (ptr, rows, cols_bytes, box_rows, box_cols_bytes, swz as u32, 0u64, 0u64);
    let cache = DESC_CACHE.get_or_init(|| Mutex::new(std::collections::HashMap::new()));
    if let Some(d) = cache.lock().get(&key) {
        return Ok(d.clone());
    }
    let d = Arc::new(make_tma_desc_2d_u8_swz(
        stream, ptr, rows, cols_bytes, box_rows, box_cols_bytes, swz,
    )?);
    cache.lock().insert(key, d.clone());
    Ok(d)
}

#[allow(clippy::too_many_arguments)]
fn cached_desc_3d(
    stream: &Arc<CudaStream>,
    ptr: u64,
    dim0_bytes: u32,
    dim1_count: u32,
    dim2_count: u32,
    stride1: u64,
    stride2: u64,
    box0_bytes: u32,
    box1: u32,
    box2: u32,
) -> Result<Arc<TmaDesc>> {
    let key = (
        ptr,
        dim0_bytes ^ (box0_bytes << 16),
        dim1_count ^ (box1 << 16),
        dim2_count ^ (box2 << 16),
        0,
        0,
        stride1,
        stride2,
    );
    let cache = DESC_CACHE.get_or_init(|| Mutex::new(std::collections::HashMap::new()));
    if let Some(d) = cache.lock().get(&key) {
        return Ok(d.clone());
    }
    let d = Arc::new(make_tma_desc_3d_u8(
        stream, ptr, dim0_bytes, dim1_count, dim2_count, stride1, stride2, box0_bytes, box1, box2,
    )?);
    cache.lock().insert(key, d.clone());
    Ok(d)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Nvfp4FullCfg {
    pub wm: u32,
    pub wn: u32,
    pub mu: u32,
    pub nu: u32,
    pub stages: u32,

    pub swz: u32,

    pub persistent: bool,
    prod_warps: u32,
    fname: &'static str,
}

const KCH: u32 = 2;
const ROWB: u32 = 32 * KCH;

impl Nvfp4FullCfg {
    pub const C_128_128_S2: Self = Self {
        wm: 2,
        wn: 2,
        mu: 4,
        nu: 8,
        stages: 2,
        swz: 0,
        persistent: false,
        prod_warps: 4,
        fname: "gn_nvfp4_full_128x128_s2",
    };
    pub const C_128_128_C256_S4: Self = Self {
        wm: 4,
        wn: 2,
        mu: 2,
        nu: 8,
        stages: 4,
        swz: 0,
        persistent: false,
        prod_warps: 4,
        fname: "gn_nvfp4_full_128x128_c256_s4",
    };

    pub const C_128_128_C256_S4_SWZ: Self = Self {
        wm: 4,
        wn: 2,
        mu: 2,
        nu: 8,
        stages: 4,
        swz: 64,
        persistent: false,
        prod_warps: 4,
        fname: "gn_nvfp4_full_128x128_c256_s4_swz",
    };
    pub const C_128_128_C256_S3_SWZ: Self = Self {
        wm: 4,
        wn: 2,
        mu: 2,
        nu: 8,
        stages: 3,
        swz: 64,
        persistent: false,
        prod_warps: 4,
        fname: "gn_nvfp4_full_128x128_c256_s3_swz",
    };

    pub const C_128_64_S3_SWZ: Self = Self {
        wm: 4,
        wn: 2,
        mu: 2,
        nu: 4,
        stages: 3,
        swz: 64,
        persistent: false,
        prod_warps: 4,
        fname: "gn_nvfp4_full_128x64_s3_swz",
    };
    pub const C_128_64_S4_SWZ: Self = Self {
        wm: 4,
        wn: 2,
        mu: 2,
        nu: 4,
        stages: 4,
        swz: 64,
        persistent: false,
        prod_warps: 4,
        fname: "gn_nvfp4_full_128x64_s4_swz",
    };

    pub const C_128_256_S3_SWZ: Self = Self {
        wm: 2,
        wn: 4,
        mu: 4,
        nu: 8,
        stages: 3,
        swz: 64,
        persistent: false,
        prod_warps: 0,
        fname: "gn_nvfp4_full_128x256_s3_swz",
    };
    pub const C_256_128_S3_SWZ: Self = Self {
        wm: 4,
        wn: 2,
        mu: 4,
        nu: 8,
        stages: 3,
        swz: 64,
        persistent: false,
        prod_warps: 4,
        fname: "gn_nvfp4_full_256x128_s3_swz",
    };

    pub const C_PERSIST_C256_S4_SWZ: Self = Self {
        wm: 4,
        wn: 2,
        mu: 2,
        nu: 8,
        stages: 4,
        swz: 64,
        persistent: true,
        prod_warps: 4,
        fname: "gn_nvfp4_full_persist_c256_s4_swz",
    };
    pub const C_PERSIST_C256_S3_SWZ: Self = Self {
        wm: 4,
        wn: 2,
        mu: 2,
        nu: 8,
        stages: 3,
        swz: 64,
        persistent: true,
        prod_warps: 4,
        fname: "gn_nvfp4_full_persist_c256_s3_swz",
    };

    pub const C_128_256_S3_SWZ_ROT: Self = Self {
        wm: 2,
        wn: 4,
        mu: 4,
        nu: 8,
        stages: 3,
        swz: 64,
        persistent: false,
        prod_warps: 0,
        fname: "gn_nvfp4_full_128x256_s3_swz_rot",
    };
    pub const C_128_128_C256_S4_SWZ_DROT: Self = Self {
        wm: 4,
        wn: 2,
        mu: 2,
        nu: 8,
        stages: 4,
        swz: 64,
        persistent: false,
        prod_warps: 4,
        fname: "gn_nvfp4_full_128x128_c256_s4_swz_drot",
    };

    pub const C_128_256_S3_SWZ_DROT: Self = Self {
        wm: 2,
        wn: 4,
        mu: 4,
        nu: 8,
        stages: 3,
        swz: 64,
        persistent: false,
        prod_warps: 4,
        fname: "gn_nvfp4_full_128x256_s3_swz_drot",
    };

    pub const ALL: [Self; 13] = [
        Self::C_128_64_S3_SWZ,
        Self::C_128_64_S4_SWZ,
        Self::C_128_128_S2,
        Self::C_128_128_C256_S4,
        Self::C_128_128_C256_S4_SWZ,
        Self::C_128_128_C256_S3_SWZ,
        Self::C_128_256_S3_SWZ,
        Self::C_256_128_S3_SWZ,
        Self::C_PERSIST_C256_S4_SWZ,
        Self::C_PERSIST_C256_S3_SWZ,
        Self::C_128_256_S3_SWZ_ROT,
        Self::C_128_128_C256_S4_SWZ_DROT,
        Self::C_128_256_S3_SWZ_DROT,
    ];

    pub fn fname(&self) -> &'static str {
        self.fname
    }
    pub fn block_m(&self) -> u32 {
        self.wm * self.mu * 16
    }
    pub fn block_n(&self) -> u32 {
        self.wn * self.nu * 8
    }
    fn threads(&self) -> u32 {
        (self.wm * self.wn + self.prod_warps) * 32
    }
    fn num_w_tiles(&self) -> u32 {
        self.block_m().div_ceil(128)
    }

    fn num_x_tiles(&self) -> u32 {
        self.block_n().div_ceil(128)
    }

    fn smem(&self) -> u32 {
        let w_sz = self.block_m() * ROWB;
        let x_sz = self.block_n() * ROWB;
        let sf_sz = KCH * 512;
        let sfa_sz = self.num_w_tiles() * sf_sz;
        let sfb_sz = self.num_x_tiles() * sf_sz;
        self.stages * (w_sz + x_sz + sfa_sz + sfb_sz) + 2 * self.stages * 8
    }
    pub fn fits(&self, m: u32, n: u32, k: u32) -> bool {

        let m_ok = if self.persistent { m % self.block_n() == 0 } else { m >= 1 };
        n % self.block_m() == 0
            && m_ok
            && k % 128 == 0
            && (k / 64) / KCH >= self.stages
            && self.smem() <= 101376
    }
}

pub struct GemmNvfp4FullKernels {
    _module: Arc<CudaModule>,
    fns: Vec<(Nvfp4FullCfg, CudaFunction)>,
    num_sms: u32,
}

static FULL_CACHE: OnceLock<Mutex<Vec<(usize, Arc<GemmNvfp4FullKernels>)>>> = OnceLock::new();
static FULL_CACHE_BF16: OnceLock<Mutex<Vec<(usize, Arc<GemmNvfp4FullKernels>)>>> = OnceLock::new();

impl GemmNvfp4FullKernels {
    pub fn for_context(ctx: &Arc<CudaContext>) -> Result<Arc<Self>> {
        Self::build(ctx, FULL_CACHE.get_or_init(|| Mutex::new(Vec::new())), &[], "gemm_nvfp4.cu")
    }

    pub fn for_context_bf16(ctx: &Arc<CudaContext>) -> Result<Arc<Self>> {
        Self::build(
            ctx,
            FULL_CACHE_BF16.get_or_init(|| Mutex::new(Vec::new())),
            &["-DSYN_OUT_BF16"],
            "gemm_nvfp4_bf16.cu",
        )
    }

    fn build(
        ctx: &Arc<CudaContext>,
        cache: &Mutex<Vec<(usize, Arc<GemmNvfp4FullKernels>)>>,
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
        let mut fns = Vec::new();
        for cfg in Nvfp4FullCfg::ALL {
            let f = load_fn(&module, cfg.fname)?;
            if cfg.smem() > 48 * 1024 {
                f.set_attribute(
                    CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    cfg.smem() as i32,
                )
                .map_err(|e| {
                    SynaptixError::Cuda(format!("set_attr nvfp4_full {}: {e:?}", cfg.fname))
                })?;
            }
            fns.push((cfg, f));
        }
        let num_sms = super::super::query_sm_count(ctx)?;
        let new = Arc::new(Self {
            fns,
            _module: module,
            num_sms,
        });
        cache.lock().push((key, new.clone()));
        Ok(new)
    }

    fn fnref(&self, cfg: Nvfp4FullCfg) -> Option<&CudaFunction> {
        self.fns.iter().find(|(c, _)| *c == cfg).map(|(_, f)| f)
    }

}

#[allow(clippy::too_many_arguments)]
pub fn gemm_nvfp4_full_cfg_view(
    kernels: &GemmNvfp4FullKernels,
    stream: &Arc<CudaStream>,
    packed_w: &CudaSlice<u8>,
    scales_w: &CudaSlice<u8>,
    packed_x: &CudaSlice<u8>,
    scales_x: &CudaSlice<u8>,
    out: &mut CudaViewMut<f16>,
    n: u32,
    k: u32,
    batch: u32,
    cfg: Nvfp4FullCfg,
) -> Result<()> {
    gemm_nvfp4_full_cfg_view_scaled(
        kernels, stream, packed_w, scales_w, packed_x, scales_x, out, n, k, batch, batch, 1.0, 0, cfg,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_nvfp4_full_cfg_view_scaled(
    kernels: &GemmNvfp4FullKernels,
    stream: &Arc<CudaStream>,
    packed_w: &CudaSlice<u8>,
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
    cfg: Nvfp4FullCfg,
) -> Result<()> {
    if !cfg.fits(batch, n, k) {
        return Err(SynaptixError::Cuda(format!(
            "nvfp4_full {}: shape/smem",
            cfg.fname
        )));
    }
    let kfn = kernels
        .fnref(cfg)
        .ok_or_else(|| SynaptixError::Cuda(format!("nvfp4_full: нет ядра {}", cfg.fname)))?;

    let sf_inner_w = sf_inner_dim(k);
    let sf_inner_x = sf_inner_dim(k);
    let k_half = k / 2;
    let (w_ptr, _rw) = packed_w.device_ptr(stream);
    let (x_ptr, _rx) = packed_x.device_ptr(stream);
    let (sw_ptr, _rsw) = scales_w.device_ptr(stream);
    let (sx_ptr, _rsx) = scales_x.device_ptr(stream);

    let x_swizzle = if cfg.swz == 64 {
        CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B
    } else {
        CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE
    };

    const W_CHUNK_BYTES: u32 = 512;
    let m_block_stride = ((k / 64) * W_CHUNK_BYTES) as u64;
    let w_dim1_count = (k / 64) * 2;
    let w_dim2_count = n / 16;
    let w_box1 = KCH * 2;
    let w_box2 = cfg.block_m() / 16;
    let w_desc = cached_desc_3d(
        stream,
        w_ptr,
        256,
        w_dim1_count,
        w_dim2_count,
        256,
        m_block_stride,
        256,
        w_box1,
        w_box2,
    )?;
    let x_desc =
        cached_desc_2d(stream, x_ptr, batch, k_half, cfg.block_n(), 64, x_swizzle)?;
    let sfa_rows = n.div_ceil(128) * (sf_inner_w * 128 / 256);
    let sfb_rows = batch.div_ceil(128) * (sf_inner_x * 128 / 256);
    const NOSWZ: CUtensorMapSwizzle = CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE;
    let sfa_desc = cached_desc_2d(stream, sw_ptr, sfa_rows, 256, KCH * 2, 256, NOSWZ)?;
    let sfb_desc = cached_desc_2d(stream, sx_ptr, sfb_rows, 256, KCH * 2, 256, NOSWZ)?;

    if cfg.persistent {
        let total_tiles = (n / cfg.block_m()) * (batch / cfg.block_n());
        let blocks_per_sm = 1u32;
        let grid = (kernels.num_sms * blocks_per_sm).min(total_tiles).max(1);
        let launch = LaunchConfig {
            grid_dim: (grid, 1, 1),
            block_dim: (cfg.threads(), 1, 1),
            shared_mem_bytes: cfg.smem(),
        };
        let mut b = stream.launch_builder(kfn);
        b.arg(&*w_desc)
            .arg(&*x_desc)
            .arg(&*sfa_desc)
            .arg(&*sfb_desc)
            .arg(&mut *out)
            .arg(&n)
            .arg(&k)
            .arg(&batch)
            .arg(&sf_inner_w)
            .arg(&sf_inner_x)
            .arg(&m_valid)
            .arg(&global_scale)
            .arg(&row_scale_ptr);
        unsafe {
            b.launch(launch).map_err(|e| {
                SynaptixError::Cuda(format!("launch nvfp4_full {}: {e:?}", cfg.fname))
            })?;
        }
        return Ok(());
    }

    let out_ptr = {
        let (p, _ro) = out.device_ptr(stream);
        p
    };

    let out_swz = match cfg.mu * 16 * 2 {
        128 => CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B,
        64 => CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B,
        _ => CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE,
    };
    let out_desc = cached_desc_2d(
        stream,
        out_ptr,
        batch,
        n * 2,
        cfg.nu * 8,
        cfg.mu * 16 * 2,
        out_swz,
    )?;
    let launch = LaunchConfig {
        grid_dim: (n / cfg.block_m(), batch.div_ceil(cfg.block_n()), 1),
        block_dim: (cfg.threads(), 1, 1),
        shared_mem_bytes: cfg.smem(),
    };
    let mut b = stream.launch_builder(kfn);
    b.arg(&*w_desc)
        .arg(&*x_desc)
        .arg(&*sfa_desc)
        .arg(&*sfb_desc)
        .arg(&mut *out)
        .arg(&n)
        .arg(&k)
        .arg(&sf_inner_w)
        .arg(&sf_inner_x)
        .arg(&m_valid)
        .arg(&*out_desc)
        .arg(&global_scale)
        .arg(&row_scale_ptr);
    unsafe {
        b.launch(launch)
            .map_err(|e| SynaptixError::Cuda(format!("launch nvfp4_full {}: {e:?}", cfg.fname)))?;
    }
    Ok(())
}
