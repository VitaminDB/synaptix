use std::sync::{Arc, Mutex, OnceLock};

use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, CudaView, CudaViewMut, LaunchConfig, PushKernelArg};
use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};

use crate::runtime::compile::{compile_module_with_opts, load_fn};

use super::dequant::*;
use super::gemv::*;
pub struct GroupedGemmKernel {
    _module: Arc<CudaModule>,
    func: CudaFunction,
}

type GgKey = (usize, &'static str, bool);
static GG_CACHE: OnceLock<Mutex<Vec<(GgKey, Arc<GroupedGemmKernel>)>>> = OnceLock::new();

fn gg_instantiation(suf: &str) -> Option<String> {
    if suf == "iq3_s128" {
        return Some("GG_BLOB(gg, deq_iq3_s128, 56, 4)\n".into());
    }
    if suf == "ptq1_0" {
        return Some("GG_BLOB(gg, deq_ptq1_0, 28, 4)\n".into());
    }
    if suf == "mxfp4" {
        return Some("GG_BLOB(gg, deq_mxfp4, 17, 1)\n".into());
    }
    let src = include_str!("../blockq_gemv.cu");
    for (from, to) in [("GEMV_BLOB(", "GG_BLOB("), ("GEMV_SYN(", "GG_SYN(")] {
        let head = format!("{from}gemv_{suf},");
        if let Some(line) = src.lines().find(|l| l.trim_start().starts_with(&head)) {
            let rest = &line.trim_start()[head.len()..];
            return Some(format!("{to}gg,{rest}\n"));
        }
    }
    None
}

impl GroupedGemmKernel {
    pub fn for_context(ctx: &Arc<CudaContext>, dtype: DType, bf16: bool) -> Result<Arc<Self>> {
        let suf = entry_suffix(dtype).ok_or(SynaptixError::Unsupported("grouped_gemm: формат не квантованный вес"))?;
        let key = (Arc::as_ptr(ctx) as usize, suf, bf16);
        let cache = GG_CACHE.get_or_init(|| Mutex::new(Vec::new()));
        if let Some((_, k)) = cache.lock().unwrap().iter().find(|(k, _)| *k == key) {
            return Ok(k.clone());
        }
        let inst = gg_instantiation(suf).ok_or(SynaptixError::Unsupported("grouped_gemm: нет ядра для формата"))?;
        let src = format!(
            "{}\n{}\n{}\n{}",
            include_str!("../ggml_tables.cuh"),
            include_str!("../blockq_decode.cuh"),
            include_str!("../blockq_gemm_grouped.cu"),
            inst
        );
        let opts: &[&str] = if bf16 { &["-DSYN_ACT_BF16"] } else { &[] };
        let module = compile_module_with_opts(ctx, &src, "blockq_gemm_grouped.cu", opts, None)?;
        let func = load_fn(&module, "gg")?;
        let new = Arc::new(Self { _module: module, func });
        cache.lock().unwrap().push((key, new.clone()));
        Ok(new)
    }
}

pub fn grouped_tiles(segments: &[(u32, u32, u32)], bm: usize) -> Vec<u32> {
    let mut out = Vec::new();
    for &(e, s, t) in segments {
        let mut r = s;
        while r < t {
            let end = (r + bm as u32).min(t);
            out.extend_from_slice(&[e, r, end, 0]);
            r = end;
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn blockq_gemm_grouped(
    kernel: &GroupedGemmKernel,
    stream: &Arc<CudaStream>,
    dtype: DType,
    w_table: &CudaView<'_, u64>,
    s_table: &CudaView<'_, u64>,
    tiles: &CudaSlice<u32>,
    n_tiles: u32,
    x: &CudaView<'_, u8>,
    x_rows: Option<&CudaView<'_, u32>>,
    y: &mut CudaViewMut<'_, u8>,
    n: u32,
    k: u32,
) -> Result<()> {
    if k % 32 != 0 || n % 2 != 0 {
        return Err(SynaptixError::Unsupported("grouped_gemm: K кратно 32, N чётное"));
    }
    let rb = gemv_row_bytes(dtype, k as usize)?;
    if n_tiles == 0 || n == 0 {
        return Ok(());
    }
    let grid = n.div_ceil(GG_BN);
    let mut bld = stream.launch_builder(&kernel.func);
    let null_rows: u64 = 0;
    bld.arg(w_table).arg(s_table).arg(tiles).arg(x);
    match x_rows {
        Some(r) => bld.arg(r),
        None => bld.arg(&null_rows),
    };
    bld.arg(&mut *y).arg(&n).arg(&k).arg(&rb);
    unsafe {
        bld.launch(LaunchConfig { grid_dim: (grid, n_tiles, 1), block_dim: (GG_THREADS, 1, 1), shared_mem_bytes: 0 })
            .map_err(|e| SynaptixError::Cuda(format!("launch blockq_gemm_grouped {dtype:?}: {e:?}")))?;
    }
    Ok(())
}

pub struct GroupedGemmFp8Kernel {
    _module: Arc<CudaModule>,
    func: CudaFunction,
    bm: usize,
}

pub fn gg8_bm(segments: &[(u32, u32, u32)]) -> usize {
    let (rows, segs) = segments
        .iter()
        .filter(|s| s.2 > s.1)
        .fold((0u64, 0u64), |(r, n), s| (r + (s.2 - s.1) as u64, n + 1));
    if segs > 0 && rows / segs >= 96 { 128 } else { 64 }
}

fn gg8_smem(bm: usize) -> u32 {
    (3 * (bm * 80 + 128 * 80) + 3 * (bm + 128) * 2 * 4) as u32
}
const GG8_BN: u32 = 128;
const GG8_THREADS: u32 = 256;

type Gg8Key = (usize, &'static str, bool, usize);
static GG8_CACHE: OnceLock<Mutex<Vec<(Gg8Key, Arc<GroupedGemmFp8Kernel>)>>> = OnceLock::new();

fn gg8_instantiation(suf: &str) -> Option<String> {
    if suf == "mxfp8_syn" {
        return Some("GG8_MX(gg8)\n".into());
    }
    gg_instantiation(suf).map(|s| s.replacen("GG_BLOB(gg,", "GG8_BLOB(gg8,", 1).replacen("GG_SYN(gg,", "GG8_SYN(gg8,", 1))
}

impl GroupedGemmFp8Kernel {
    pub fn for_context(ctx: &Arc<CudaContext>, dtype: DType, bf16: bool, bm: usize) -> Result<Arc<Self>> {
        crate::runtime::caps::DeviceCaps::for_context(ctx).require(crate::runtime::caps::Feature::Fp8Mma)?;
        if bm != 64 && bm != 128 {
            return Err(SynaptixError::Unsupported("grouped_gemm_fp8: высота тайла 64 или 128"));
        }
        let suf = entry_suffix(dtype).ok_or(SynaptixError::Unsupported("grouped_gemm_fp8: формат не квантованный вес"))?;
        let key = (Arc::as_ptr(ctx) as usize, suf, bf16, bm);
        let cache = GG8_CACHE.get_or_init(|| Mutex::new(Vec::new()));
        if let Some((_, k)) = cache.lock().unwrap().iter().find(|(k, _)| *k == key) {
            return Ok(k.clone());
        }
        let inst = gg8_instantiation(suf).ok_or(SynaptixError::Unsupported("grouped_gemm_fp8: нет ядра для формата"))?;
        let src = format!(
            "{}\n{}\n{}\n{}",
            include_str!("../ggml_tables.cuh"),
            include_str!("../blockq_decode.cuh"),
            include_str!("../blockq_gemm_grouped_fp8.cu"),
            inst
        );
        let bm_def = format!("-DG8_BM={bm}");
        let mut opts: Vec<&str> = vec![&bm_def];
        if bf16 {
            opts.push("-DSYN_ACT_BF16");
        }
        let module = compile_module_with_opts(ctx, &src, "blockq_gemm_grouped_fp8.cu", &opts, None)?;
        let func = load_fn(&module, "gg8")?;
        func.set_attribute(
            cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            gg8_smem(bm) as i32,
        )
        .map_err(|e| SynaptixError::Cuda(format!("grouped_gemm_fp8: лимит smem: {e:?}")))?;
        let new = Arc::new(Self { _module: module, func, bm });
        cache.lock().unwrap().push((key, new.clone()));
        Ok(new)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn blockq_gemm_grouped_fp8(
    kernel: &GroupedGemmFp8Kernel,
    stream: &Arc<CudaStream>,
    dtype: DType,
    w_table: &CudaView<'_, u64>,
    s_table: &CudaView<'_, u64>,
    tiles: &CudaSlice<u32>,
    n_tiles: u32,
    xq: &CudaView<'_, u8>,
    xs: &CudaView<'_, u8>,
    x_rows: Option<&CudaView<'_, u32>>,
    y: &mut CudaViewMut<'_, u8>,
    n: u32,
    k: u32,
) -> Result<()> {
    if k % 32 != 0 || n % 2 != 0 {
        return Err(SynaptixError::Unsupported("grouped_gemm_fp8: K кратно 32, N чётное"));
    }
    let rb = gemv_row_bytes(dtype, k as usize)?;
    if n_tiles == 0 || n == 0 {
        return Ok(());
    }
    let grid = n.div_ceil(GG8_BN);
    let mut bld = stream.launch_builder(&kernel.func);
    let null_rows: u64 = 0;
    bld.arg(w_table).arg(s_table).arg(tiles).arg(xq).arg(xs);
    match x_rows {
        Some(r) => bld.arg(r),
        None => bld.arg(&null_rows),
    };
    bld.arg(&mut *y).arg(&n).arg(&k).arg(&rb);
    unsafe {
        bld.launch(LaunchConfig { grid_dim: (grid, n_tiles, 1), block_dim: (GG8_THREADS, 1, 1), shared_mem_bytes: gg8_smem(kernel.bm) })
            .map_err(|e| SynaptixError::Cuda(format!("launch blockq_gemm_grouped_fp8 {dtype:?}: {e:?}")))?;
    }
    Ok(())
}

#[derive(Clone, Copy, Default)]
pub struct GemvGroupPtr {
    pub w: u64,
    pub s: u64,
    pub n: u32,
}

#[allow(clippy::too_many_arguments)]
pub fn blockq_gemv_grouped(
    kernels: &BlockqGemvKernels,
    stream: &Arc<CudaStream>,
    dtype: DType,
    groups: &[GemvGroupPtr],
    x: u64,
    out: u64,
    k: u32,
) -> Result<()> {
    if groups.is_empty() || groups.len() > 4 {
        return Err(SynaptixError::Unsupported("blockq_gemv_grouped: 1..=4 группы"));
    }
    let rb = gemv_row_bytes(dtype, k as usize)?;
    let mut g = [GemvGroupPtr::default(); 4];
    g[..groups.len()].copy_from_slice(groups);
    let total: u32 = groups.iter().map(|g| g.n).sum();
    if total == 0 {
        return Ok(());
    }

    let mut c = [total; 3];
    let mut acc = 0u32;
    for (i, gr) in groups.iter().enumerate().take(3) {
        acc += gr.n;
        c[i] = acc;
    }
    let f = kernels.func_by("grouped", dtype)?;
    let lpr = gemv_lpr(k);
    let grid = total.div_ceil(GEMV_WARPS * (32 / lpr));
    let mut bld = stream.launch_builder(f);
    bld.arg(&g[0].w).arg(&g[1].w).arg(&g[2].w).arg(&g[3].w);
    bld.arg(&g[0].s).arg(&g[1].s).arg(&g[2].s).arg(&g[3].s);
    bld.arg(&c[0]).arg(&c[1]).arg(&c[2]).arg(&x).arg(&out).arg(&total).arg(&k).arg(&rb).arg(&lpr);
    unsafe {
        bld.launch(LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (GEMV_THREADS, 1, 1), shared_mem_bytes: 0 })
            .map_err(|e| SynaptixError::Cuda(format!("launch blockq_gemv_grouped {dtype:?}: {e:?}")))?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn blockq_gemv_indexed_acc(
    kernels: &BlockqGemvKernels,
    stream: &Arc<CudaStream>,
    dtype: DType,
    w_table: u64,
    s_table: u64,
    idx: u64,
    pw: u64,
    x: u64,
    acc: u64,
    experts: u32,
    pairs: u32,
    n: u32,
    k: u32,
    rows_per_pair: bool,
) -> Result<()> {
    let rb = gemv_row_bytes(dtype, k as usize)?;
    if n == 0 || pairs == 0 {
        return Ok(());
    }
    let f = kernels.func_by("indexed_acc", dtype)?;
    let lpr = gemv_lpr(k);
    let grid = n.div_ceil(GEMV_WARPS * (32 / lpr));
    let rpp: i32 = rows_per_pair as i32;
    let mut bld = stream.launch_builder(f);
    bld.arg(&w_table).arg(&s_table).arg(&idx).arg(&pw).arg(&x).arg(&acc).arg(&n).arg(&k).arg(&rb).arg(&experts).arg(&rpp).arg(&lpr);
    unsafe {
        bld.launch(LaunchConfig { grid_dim: (grid, pairs, 1), block_dim: (GEMV_THREADS, 1, 1), shared_mem_bytes: 0 })
            .map_err(|e| SynaptixError::Cuda(format!("launch blockq_gemv_indexed_acc {dtype:?}: {e:?}")))?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn blockq_gemv_indexed_swiglu(
    kernels: &BlockqGemvKernels,
    stream: &Arc<CudaStream>,
    dtype: DType,
    w_table: u64,
    s_table: u64,
    idx: u64,
    x: u64,
    out: u64,
    experts: u32,
    pairs: u32,
    inter: u32,
    k: u32,
    rows_per_pair: bool,
) -> Result<()> {
    let rb = gemv_row_bytes(dtype, k as usize)?;
    if inter == 0 || pairs == 0 {
        return Ok(());
    }
    let f = kernels.func_by("indexed_swiglu", dtype)?;
    let lpr = gemv_lpr(k);
    let grid = inter.div_ceil(GEMV_WARPS * (32 / lpr));
    let rpp: i32 = rows_per_pair as i32;
    let mut bld = stream.launch_builder(f);
    bld.arg(&w_table).arg(&s_table).arg(&idx).arg(&x).arg(&out).arg(&inter).arg(&k).arg(&rb).arg(&experts).arg(&rpp).arg(&lpr);
    unsafe {
        bld.launch(LaunchConfig { grid_dim: (grid, pairs, 1), block_dim: (GEMV_THREADS, 1, 1), shared_mem_bytes: 0 })
            .map_err(|e| SynaptixError::Cuda(format!("launch blockq_gemv_indexed_swiglu {dtype:?}: {e:?}")))?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn blockq_gemv_indexed_relu2c(
    kernels: &BlockqGemvKernels,
    stream: &Arc<CudaStream>,
    dtype: DType,
    w_table: u64,
    s_table: u64,
    idx: u64,
    x: u64,
    out: u64,
    experts: u32,
    pairs: u32,
    n: u32,
    k: u32,
    rows_per_pair: bool,
    lim: f32,
) -> Result<()> {
    let rb = gemv_row_bytes(dtype, k as usize)?;
    if n == 0 || pairs == 0 {
        return Ok(());
    }
    let f = kernels.func_by("indexed_relu2c", dtype)?;
    let lpr = gemv_lpr(k);
    let grid = n.div_ceil(GEMV_WARPS * (32 / lpr));
    let rpp: i32 = rows_per_pair as i32;
    let mut bld = stream.launch_builder(f);
    bld.arg(&w_table).arg(&s_table).arg(&idx).arg(&x).arg(&out).arg(&n).arg(&k).arg(&rb).arg(&experts).arg(&rpp).arg(&lpr).arg(&lim);
    unsafe {
        bld.launch(LaunchConfig { grid_dim: (grid, pairs, 1), block_dim: (GEMV_THREADS, 1, 1), shared_mem_bytes: 0 })
            .map_err(|e| SynaptixError::Cuda(format!("launch blockq_gemv_indexed_relu2c {dtype:?}: {e:?}")))?;
    }
    Ok(())
}
