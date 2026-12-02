use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, CudaView, CudaViewMut, LaunchConfig, PushKernelArg};
use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};
use synaptix_core::quant::GgmlType;

use crate::runtime::compile::{compile_module_with_opts, load_fn};

pub struct BlockqDequantKernels {
    _module: Arc<CudaModule>,
    fns: HashMap<&'static str, CudaFunction>,
    gather_fns: HashMap<&'static str, CudaFunction>,
    ptq1_0_mxfp8: CudaFunction,
}

static CACHE: OnceLock<Mutex<Vec<(usize, Arc<BlockqDequantKernels>)>>> = OnceLock::new();
static CACHE_BF16: OnceLock<Mutex<Vec<(usize, Arc<BlockqDequantKernels>)>>> = OnceLock::new();

pub fn entry_suffix(dtype: DType) -> Option<&'static str> {
    Some(match dtype {
        DType::NVFP4 => "nvfp4_syn",
        DType::MXFP8 => "mxfp8_syn",
        DType::Sq { bits: 1 } => "sq1",
        DType::Sq { bits: 2 } => "sq2",
        DType::Sq { bits: 3 } => "sq3",
        DType::Sq { bits: 4 } => "sq4",
        DType::Sq { bits: 5 } => "sq5",
        DType::Sq { bits: 6 } => "sq6",
        DType::Sq { bits: 7 } => "sq7",
        DType::Sq { bits: 8 } => "sq8",
        DType::Ggml(t) => {
            use GgmlType::*;
            match t {
                Q4_0 => "q4_0",
                Q4_1 => "q4_1",
                Q5_0 => "q5_0",
                Q5_1 => "q5_1",
                Q8_0 => "q8_0",
                Q8_1 => "q8_1",
                Q8K => "q8_k",
                Q1_0 => "q1_0",
                Q2_0 => "q2_0",
                Mxfp4 => "mxfp4",
                Nvfp4 => "nvfp4",
                Iq4Nl => "iq4_nl",
                Q2K => "q2_k",
                Q3K => "q3_k",
                Q4K => "q4_k",
                Q5K => "q5_k",
                Q6K => "q6_k",
                Iq4Xs => "iq4_xs",
                Iq2Xxs => "iq2_xxs",
                Iq2Xs => "iq2_xs",
                Iq2S => "iq2_s",
                Iq3Xxs => "iq3_xxs",
                Iq3S => "iq3_s",
                Iq3S128 => "iq3_s128",
                Iq1S => "iq1_s",
                Iq1M => "iq1_m",
                Tq1_0 => "tq1_0",
                Tq2_0 => "tq2_0",
                Ptq1_0 => "ptq1_0",
                _ => return None,
            }
        }
        _ => return None,
    })
}

pub(crate) const SUFFIXES: &[&str] = &[
    "sq1", "sq2", "sq3", "sq4", "sq5", "sq6", "sq7", "sq8", "q4_0", "q4_1", "q5_0", "q5_1", "q8_0",
    "q1_0", "q2_0", "mxfp4", "nvfp4", "iq4_nl", "q2_k", "q3_k", "q4_k", "q5_k", "q6_k", "iq4_xs",
    "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s", "iq3_s128", "iq1_s", "iq1_m", "tq1_0", "tq2_0",
    "ptq1_0",
];

pub(crate) const DEQ_ONLY_SUFFIXES: &[&str] = &["q8_1", "q8_k", "nvfp4_syn", "mxfp8_syn"];

pub fn module_source() -> String {
    format!(
        "{}\n{}\n{}",
        include_str!("../ggml_tables.cuh"),
        include_str!("../blockq_decode.cuh"),
        include_str!("../blockq_dequant.cu")
    )
}

pub fn gemv_module_source() -> String {
    format!(
        "{}\n{}\n{}",
        include_str!("../ggml_tables.cuh"),
        include_str!("../blockq_decode.cuh"),
        include_str!("../blockq_gemv.cu")
    )
}

pub const MODULE_OPTS: &[&str] = &["--fmad=false"];

impl BlockqDequantKernels {
    pub fn for_context(ctx: &Arc<CudaContext>) -> Result<Arc<Self>> {
        Self::build(ctx, CACHE.get_or_init(|| Mutex::new(Vec::new())), MODULE_OPTS, "blockq_dequant.cu")
    }

    pub fn for_context_bf16(ctx: &Arc<CudaContext>) -> Result<Arc<Self>> {
        Self::build(
            ctx,
            CACHE_BF16.get_or_init(|| Mutex::new(Vec::new())),
            &["--fmad=false", "-DSYN_OUT_BF16"],
            "blockq_dequant_bf16.cu",
        )
    }

    pub(crate) fn build(
        ctx: &Arc<CudaContext>,
        cache: &Mutex<Vec<(usize, Arc<Self>)>>,
        opts: &[&str],
        tag: &'static str,
    ) -> Result<Arc<Self>> {
        let key = Arc::as_ptr(ctx) as usize;
        {
            let g = cache.lock().unwrap();
            if let Some((_, v)) = g.iter().find(|(k, _)| *k == key) {
                return Ok(v.clone());
            }
        }
        let src = module_source();
        let module = compile_module_with_opts(ctx, &src, tag, opts, None)?;
        let mut fns = HashMap::new();
        let mut gather_fns = HashMap::new();
        for suf in SUFFIXES.iter().chain(DEQ_ONLY_SUFFIXES) {
            let name = format!("deq_{suf}");
            fns.insert(*suf, load_fn(&module, &name)?);
            if !matches!(*suf, "nvfp4_syn" | "mxfp8_syn") {
                gather_fns.insert(*suf, load_fn(&module, &format!("deqg_{suf}"))?);
            }
        }
        let ptq1_0_mxfp8 = load_fn(&module, "deq_ptq1_0_mxfp8")?;
        let new = Arc::new(Self { _module: module, fns, gather_fns, ptq1_0_mxfp8 });
        cache.lock().unwrap().push((key, new.clone()));
        Ok(new)
    }

    pub(crate) fn func(&self, dtype: DType) -> Result<&CudaFunction> {
        let suf = entry_suffix(dtype).ok_or(SynaptixError::Unsupported("blockq_dequant: формат не квантованный вес"))?;
        self.fns.get(suf).ok_or(SynaptixError::Unsupported("blockq_dequant: нет точки входа"))
    }

    pub(crate) fn gather_func(&self, dtype: DType) -> Result<&CudaFunction> {
        let suf = entry_suffix(dtype).ok_or(SynaptixError::Unsupported("blockq_gather_dequant: формат не квантованный вес"))?;
        self.gather_fns.get(suf).ok_or(SynaptixError::Unsupported("blockq_gather_dequant: только одноблобные форматы"))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn blockq_gather_dequant(
    kernels: &BlockqDequantKernels,
    stream: &Arc<CudaStream>,
    dtype: DType,
    table: &CudaView<'_, u8>,
    ids: &CudaView<'_, u32>,
    out: &mut CudaViewMut<'_, u8>,
    n_ids: u32,
    vocab: u32,
    k: u32,
) -> Result<()> {
    let rb = row_bytes(dtype, k as usize)? as u32;
    if table.len() < vocab as usize * rb as usize {
        return Err(SynaptixError::Unsupported("blockq_gather_dequant: таблица короче vocab × row_bytes"));
    }
    if ids.len() < n_ids as usize {
        return Err(SynaptixError::Unsupported("blockq_gather_dequant: ids короче n_ids"));
    }
    if out.len() < n_ids as usize * k as usize * 2 {
        return Err(SynaptixError::Unsupported("blockq_gather_dequant: out короче n_ids × k"));
    }
    if n_ids == 0 {
        return Ok(());
    }
    let f = kernels.gather_func(dtype)?;
    let total = n_ids * (k / 32);
    let block = 256u32;
    let grid = total.div_ceil(block).max(1);
    let mut bld = stream.launch_builder(f);
    bld.arg(table).arg(ids).arg(&mut *out).arg(&n_ids).arg(&vocab).arg(&k).arg(&rb);
    unsafe {
        bld.launch(LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (block, 1, 1), shared_mem_bytes: 0 })
            .map_err(|e| SynaptixError::Cuda(format!("launch blockq_gather_dequant {dtype:?}: {e:?}")))?;
    }
    Ok(())
}

pub fn row_bytes(dtype: DType, k: usize) -> Result<usize> {
    if k % 32 != 0 {
        return Err(SynaptixError::Unsupported("blockq_dequant: K должно быть кратно 32"));
    }
    synaptix_core::quant::block_row_bytes(dtype, k)
        .ok_or(SynaptixError::Unsupported("blockq_dequant: K не кратен блоку формата"))
}

#[allow(clippy::too_many_arguments)]
pub fn blockq_dequant_raw(
    kernels: &BlockqDequantKernels,
    stream: &Arc<CudaStream>,
    dtype: DType,
    src: &CudaView<'_, u8>,
    out_ptr: &mut CudaViewMut<'_, u8>,
    rows: u32,
    k: u32,
) -> Result<()> {
    let rb = row_bytes(dtype, k as usize)? as u32;
    if src.len() < rows as usize * rb as usize {
        return Err(SynaptixError::Unsupported("blockq_dequant: src короче rows × row_bytes"));
    }
    if out_ptr.len() < rows as usize * k as usize * 2 {
        return Err(SynaptixError::Unsupported("blockq_dequant: out короче rows × k"));
    }
    let f = kernels.func(dtype)?;
    let total = rows * (k / 32);
    let block = 256u32;
    let grid = total.div_ceil(block).max(1);
    let mut bld = stream.launch_builder(f);
    bld.arg(src).arg(&mut *out_ptr).arg(&rows).arg(&k).arg(&rb);
    unsafe {
        bld.launch(LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (block, 1, 1), shared_mem_bytes: 0 })
            .map_err(|e| SynaptixError::Cuda(format!("launch blockq_dequant {dtype:?}: {e:?}")))?;
    }
    Ok(())
}

pub fn blockq_dequant(
    kernels: &BlockqDequantKernels,
    stream: &Arc<CudaStream>,
    dtype: DType,
    src: &CudaSlice<u8>,
    out: &mut CudaSlice<u8>,
    rows: u32,
    k: u32,
) -> Result<()> {
    let src_v = src.as_view();
    let mut out_v = out.as_view_mut();
    blockq_dequant_raw(kernels, stream, dtype, &src_v, &mut out_v, rows, k)
}

#[allow(clippy::too_many_arguments)]
pub fn blockq_dequant_band_syn(
    kernels: &BlockqDequantKernels,
    stream: &Arc<CudaStream>,
    dtype: DType,
    packed: &CudaView<'_, u8>,
    scales: &CudaView<'_, u8>,
    out: &mut CudaViewMut<'_, u8>,
    rows: u32,
    k: u32,
    row_off: u32,
) -> Result<()> {
    if !matches!(dtype, DType::NVFP4 | DType::MXFP8) {
        return Err(SynaptixError::Unsupported("blockq_dequant_band_syn: только NVFP4/MXFP8"));
    }
    if k % 32 != 0 {
        return Err(SynaptixError::Unsupported("blockq_dequant_band_syn: K должно быть кратно 32"));
    }
    if out.len() < rows as usize * k as usize * 2 {
        return Err(SynaptixError::Unsupported("blockq_dequant_band_syn: out короче rows × k"));
    }
    let f = kernels.func(dtype)?;
    let total = rows * (k / 32);
    let block = 256u32;
    let grid = total.div_ceil(block).max(1);
    let mut bld = stream.launch_builder(f);
    bld.arg(packed).arg(scales).arg(&mut *out).arg(&rows).arg(&k).arg(&row_off);
    unsafe {
        bld.launch(LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (block, 1, 1), shared_mem_bytes: 0 })
            .map_err(|e| SynaptixError::Cuda(format!("launch blockq_dequant_band {dtype:?}: {e:?}")))?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn blockq_dequant_ptq1_0_mxfp8(
    kernels: &BlockqDequantKernels,
    stream: &Arc<CudaStream>,
    src: &CudaView<'_, u8>,
    out_fp8: &mut CudaViewMut<'_, u8>,
    out_scales: &mut CudaViewMut<'_, u8>,
    rows: u32,
    k: u32,
) -> Result<()> {
    if k % 128 != 0 {
        return Err(SynaptixError::Unsupported("deq_ptq1_0_mxfp8: K must be multiple of 128"));
    }
    let rb = row_bytes(DType::Ggml(GgmlType::Ptq1_0), k as usize)? as u32;
    let total = rows * (k / 128);
    let block = 256u32;
    let grid = total.div_ceil(block).max(1);
    let mut bld = stream.launch_builder(&kernels.ptq1_0_mxfp8);
    bld.arg(src).arg(&mut *out_fp8).arg(&mut *out_scales).arg(&rows).arg(&k).arg(&rb);
    unsafe {
        bld.launch(LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (block, 1, 1), shared_mem_bytes: 0 })
            .map_err(|e| SynaptixError::Cuda(format!("launch deq_ptq1_0_mxfp8: {e:?}")))?;
    }
    Ok(())
}
