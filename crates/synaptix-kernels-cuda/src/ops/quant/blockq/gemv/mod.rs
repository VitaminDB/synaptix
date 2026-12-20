use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, CudaView, CudaViewMut, LaunchConfig, PushKernelArg};
use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};
use synaptix_core::quant::GgmlType;

use crate::runtime::compile::{compile_module_with_opts, load_fn};

use super::dequant::*;
pub struct BlockqGemvKernels {
    _module: Arc<CudaModule>,
    fns: HashMap<&'static str, CudaFunction>,
    batched: HashMap<&'static str, CudaFunction>,
    indexed: HashMap<&'static str, CudaFunction>,
    grouped: HashMap<&'static str, CudaFunction>,
    indexed_acc: HashMap<&'static str, CudaFunction>,
    indexed_swiglu: HashMap<&'static str, CudaFunction>,
    indexed_relu2c: HashMap<&'static str, CudaFunction>,
    q8_quant: CudaFunction,
    ptq1_dp4a: [CudaFunction; 8],
    ptq1_dp4a_m1_smem: CudaFunction,
    ptq1_dp4a_m1_swiglu: CudaFunction,
    q8_scratch: CudaSlice<u8>,
}

static GEMV_CACHE: OnceLock<Mutex<Vec<(usize, Arc<BlockqGemvKernels>)>>> = OnceLock::new();
static GEMV_CACHE_BF16: OnceLock<Mutex<Vec<(usize, Arc<BlockqGemvKernels>)>>> = OnceLock::new();

pub(crate) const GEMV_WARPS: u32 = 4;
pub(crate) const GEMV_THREADS: u32 = GEMV_WARPS * 32;

pub(crate) fn gemv_lpr(k: u32) -> u32 {
    match k / 32 {
        s if s >= 64 => 32,
        s if s >= 32 => 16,
        _ => 8,
    }
}

pub(crate) fn ptq1_lpr(k: u32) -> u32 {
    let nblk = k / 128;
    for &c in &[32u32, 16, 8, 4] {
        if nblk >= c && nblk % c == 0 {
            return c;
        }
    }
    8
}
pub const GEMV_MAX_M: usize = 8;

pub const GEMV_MODULE_OPTS: &[&str] = &[];

impl BlockqGemvKernels {

    pub fn for_context(ctx: &Arc<CudaContext>) -> Result<Arc<Self>> {
        Self::build(ctx, GEMV_CACHE.get_or_init(|| Mutex::new(Vec::new())), &[], "blockq_gemv.cu")
    }

    pub fn for_context_bf16(ctx: &Arc<CudaContext>) -> Result<Arc<Self>> {
        Self::build(
            ctx,
            GEMV_CACHE_BF16.get_or_init(|| Mutex::new(Vec::new())),
            &["-DSYN_ACT_BF16"],
            "blockq_gemv_bf16.cu",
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
        let src = gemv_module_source();
        let module = compile_module_with_opts(ctx, &src, tag, opts, None)?;
        let mut fns = HashMap::new();
        let mut batched = HashMap::new();
        let mut indexed = HashMap::new();
        let mut grouped = HashMap::new();
        let mut indexed_acc = HashMap::new();
        let mut indexed_swiglu = HashMap::new();
        let mut indexed_relu2c = HashMap::new();
        for suf in SUFFIXES.iter().chain(["nvfp4_syn", "mxfp8_syn"].iter()) {
            fns.insert(*suf, load_fn(&module, &format!("gemv_{suf}"))?);
            batched.insert(*suf, load_fn(&module, &format!("gemv_{suf}_batched"))?);
            indexed.insert(*suf, load_fn(&module, &format!("gemv_{suf}_indexed"))?);
            grouped.insert(*suf, load_fn(&module, &format!("gemv_{suf}_grouped"))?);
            indexed_acc.insert(*suf, load_fn(&module, &format!("gemv_{suf}_indexed_acc"))?);
        }
        indexed_swiglu.insert("iq3_s128", load_fn(&module, "gemv_iq3_s128_indexed_swiglu")?);
        indexed_relu2c.insert("mxfp4", load_fn(&module, "gemv_mxfp4_indexed_relu2c")?);
        let q8_quant = load_fn(&module, "quantize_q8_1_syn")?;
        let ptq1_dp4a = [
            load_fn(&module, "gemv_ptq1_0_dp4a_m1")?,
            load_fn(&module, "gemv_ptq1_0_dp4a_m2")?,
            load_fn(&module, "gemv_ptq1_0_dp4a_m3")?,
            load_fn(&module, "gemv_ptq1_0_dp4a_m4")?,
            load_fn(&module, "gemv_ptq1_0_dp4a_m5")?,
            load_fn(&module, "gemv_ptq1_0_dp4a_m6")?,
            load_fn(&module, "gemv_ptq1_0_dp4a_m7")?,
            load_fn(&module, "gemv_ptq1_0_dp4a_m8")?,
        ];

        let ptq1_dp4a_m1_smem = load_fn(&module, "gemv_ptq1_0_dp4a_m1_smem")?;
        let ptq1_dp4a_m1_swiglu = load_fn(&module, "gemv_ptq1_0_dp4a_m1_swiglu")?;

        let q8_scratch = ctx
            .default_stream()
            .alloc_zeros::<u8>(512 * 1024)
            .map_err(|e| SynaptixError::Cuda(format!("q8_scratch alloc: {e:?}")))?;
        let new = Arc::new(Self {
            _module: module,
            fns,
            batched,
            indexed,
            grouped,
            indexed_acc,
            indexed_swiglu,
            indexed_relu2c,
            q8_quant,
            ptq1_dp4a,
            ptq1_dp4a_m1_smem,
            ptq1_dp4a_m1_swiglu,
            q8_scratch,
        });
        cache.lock().unwrap().push((key, new.clone()));
        Ok(new)
    }

    pub(crate) fn func(&self, dtype: DType) -> Result<&CudaFunction> {
        let suf = entry_suffix(dtype).ok_or(SynaptixError::Unsupported("blockq_gemv: формат не квантованный вес"))?;
        self.fns.get(suf).ok_or(SynaptixError::Unsupported("blockq_gemv: нет ядра для формата"))
    }

    pub(crate) fn func_batched(&self, dtype: DType) -> Result<&CudaFunction> {
        let suf = entry_suffix(dtype).ok_or(SynaptixError::Unsupported("blockq_gemv: формат не квантованный вес"))?;
        self.batched.get(suf).ok_or(SynaptixError::Unsupported("blockq_gemv: нет батчевого ядра"))
    }

    pub(crate) fn func_by(&self, map: &'static str, dtype: DType) -> Result<&CudaFunction> {
        let suf = entry_suffix(dtype).ok_or(SynaptixError::Unsupported("blockq_gemv: формат не квантованный вес"))?;
        let m = match map {
            "grouped" => &self.grouped,
            "indexed_swiglu" => &self.indexed_swiglu,
            "indexed_relu2c" => &self.indexed_relu2c,
            _ => &self.indexed_acc,
        };
        m.get(suf).ok_or(SynaptixError::Unsupported("blockq_gemv: нет ядра для формата"))
    }

    pub(crate) fn func_indexed(&self, dtype: DType) -> Result<&CudaFunction> {
        let suf = entry_suffix(dtype).ok_or(SynaptixError::Unsupported("blockq_gemv: формат не квантованный вес"))?;
        self.indexed.get(suf).ok_or(SynaptixError::Unsupported("blockq_gemv: нет индексного ядра"))
    }
}

pub(crate) fn gemv_row_bytes(dtype: DType, k: usize) -> Result<u32> {
    if k % 32 != 0 {
        return Err(SynaptixError::Unsupported("blockq_gemv: K должно быть кратно 32"));
    }
    match dtype {
        DType::NVFP4 | DType::MXFP8 => Ok(0),
        _ => synaptix_core::quant::block_row_bytes(dtype, k)
            .map(|b| b as u32)
            .ok_or(SynaptixError::Unsupported("blockq_gemv: K не кратен блоку формата")),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn blockq_gemv(
    kernels: &BlockqGemvKernels,
    stream: &Arc<CudaStream>,
    dtype: DType,
    w: &CudaView<'_, u8>,
    sw: &CudaView<'_, u8>,
    x: &CudaView<'_, u8>,
    out: &mut CudaViewMut<'_, u8>,
    n: u32,
    k: u32,
    m: u32,
    x_stride: u32,
    out_stride: u32,
) -> Result<()> {
    if m == 0 || m as usize > GEMV_MAX_M {
        return Err(SynaptixError::Unsupported("blockq_gemv: M должно быть в 1..=8"));
    }
    let rb = gemv_row_bytes(dtype, k as usize)?;
    if n == 0 {
        return Ok(());
    }
    if dtype == DType::Ggml(GgmlType::Ptq1_0) && (k as usize) % 128 == 0 {
        let q8_bytes = (m as usize) * (k as usize / 128) * 160;
        if q8_bytes <= kernels.q8_scratch.len() {
            let total_q8_blocks = m * (k / 32);
            let qgrid = total_q8_blocks.div_ceil(4);
            let mut qbld = stream.launch_builder(&kernels.q8_quant);
            qbld.arg(x).arg(&kernels.q8_scratch).arg(&k).arg(&m).arg(&x_stride);
            unsafe {
                qbld.launch(LaunchConfig { grid_dim: (qgrid, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })
                    .map_err(|e| SynaptixError::Cuda(format!("launch quantize_q8_1_syn: {e:?}")))?;
            }
            let lpr = ptq1_lpr(k);
            let grid = n.div_ceil(GEMV_WARPS * (32 / lpr));
            if m == 1 && q8_bytes <= 32768 {
                let mut bld = stream.launch_builder(&kernels.ptq1_dp4a_m1_smem);
                bld.arg(w)
                    .arg(&kernels.q8_scratch)
                    .arg(&mut *out)
                    .arg(&n)
                    .arg(&k)
                    .arg(&rb)
                    .arg(&lpr);
                unsafe {
                    bld.launch(LaunchConfig {
                        grid_dim: (grid, 1, 1),
                        block_dim: (GEMV_THREADS, 1, 1),
                        shared_mem_bytes: q8_bytes as u32,
                    })
                    .map_err(|e| SynaptixError::Cuda(format!("launch gemv_ptq1_0_dp4a_m1_smem: {e:?}")))?;
                }
                return Ok(());
            }
            let func = &kernels.ptq1_dp4a[(m as usize) - 1];
            let mut bld = stream.launch_builder(func);
            bld.arg(w)
                .arg(&kernels.q8_scratch)
                .arg(&mut *out)
                .arg(&n)
                .arg(&k)
                .arg(&out_stride)
                .arg(&rb)
                .arg(&lpr);
            unsafe {
                bld.launch(LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (GEMV_THREADS, 1, 1), shared_mem_bytes: 0 })
                    .map_err(|e| SynaptixError::Cuda(format!("launch gemv_ptq1_0_dp4a: {e:?}")))?;
            }
            return Ok(());
        }
    }
    let f = kernels.func(dtype)?;
    let lpr = gemv_lpr(k);
    let grid = n.div_ceil(GEMV_WARPS * (32 / lpr));
    let mi = m as i32;
    let mut bld = stream.launch_builder(f);
    bld.arg(w).arg(sw).arg(x).arg(&mut *out).arg(&n).arg(&k).arg(&mi).arg(&x_stride).arg(&out_stride).arg(&rb).arg(&lpr);
    unsafe {
        bld.launch(LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (GEMV_THREADS, 1, 1), shared_mem_bytes: 0 })
            .map_err(|e| SynaptixError::Cuda(format!("launch blockq_gemv {dtype:?}: {e:?}")))?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn blockq_gemv_batched(
    kernels: &BlockqGemvKernels,
    stream: &Arc<CudaStream>,
    dtype: DType,
    w_ptrs: &CudaSlice<u64>,
    sw_ptrs: &CudaSlice<u64>,
    x_ptrs: &CudaSlice<u64>,
    out_ptrs: &CudaSlice<u64>,
    experts: u32,
    n: u32,
    k: u32,
) -> Result<()> {
    let rb = gemv_row_bytes(dtype, k as usize)?;
    if n == 0 || experts == 0 {
        return Ok(());
    }
    let f = kernels.func_batched(dtype)?;
    let lpr = gemv_lpr(k);
    let grid = n.div_ceil(GEMV_WARPS * (32 / lpr));
    let mut bld = stream.launch_builder(f);
    bld.arg(w_ptrs).arg(sw_ptrs).arg(x_ptrs).arg(out_ptrs).arg(&n).arg(&k).arg(&rb).arg(&lpr);
    unsafe {
        bld.launch(LaunchConfig { grid_dim: (grid, experts, 1), block_dim: (GEMV_THREADS, 1, 1), shared_mem_bytes: 0 })
            .map_err(|e| SynaptixError::Cuda(format!("launch blockq_gemv_batched {dtype:?}: {e:?}")))?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn blockq_gemv_indexed(
    kernels: &BlockqGemvKernels,
    stream: &Arc<CudaStream>,
    dtype: DType,
    w_table: &CudaView<'_, u64>,
    sw_table: &CudaView<'_, u64>,
    idx: &CudaView<'_, u32>,
    x: &CudaView<'_, u8>,
    out: &mut CudaViewMut<'_, u8>,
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
    let f = kernels.func_indexed(dtype)?;
    let lpr = gemv_lpr(k);
    let grid = n.div_ceil(GEMV_WARPS * (32 / lpr));
    let rpp: i32 = rows_per_pair as i32;
    let mut bld = stream.launch_builder(f);
    bld.arg(w_table).arg(sw_table).arg(idx).arg(x).arg(&mut *out).arg(&n).arg(&k).arg(&rb).arg(&experts).arg(&rpp).arg(&lpr);
    unsafe {
        bld.launch(LaunchConfig { grid_dim: (grid, pairs, 1), block_dim: (GEMV_THREADS, 1, 1), shared_mem_bytes: 0 })
            .map_err(|e| SynaptixError::Cuda(format!("launch blockq_gemv_indexed {dtype:?}: {e:?}")))?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn blockq_ptq1_swiglu_m1(
    kernels: &BlockqGemvKernels,
    stream: &Arc<CudaStream>,
    wg: &CudaView<'_, u8>,
    wu: &CudaView<'_, u8>,
    x: &CudaView<'_, u8>,
    out: &mut CudaViewMut<'_, u8>,
    n: u32,
    k: u32,
) -> Result<()> {
    if (k as usize) % 128 != 0 {
        return Err(SynaptixError::Unsupported("blockq_ptq1_swiglu_m1: K must be multiple of 128"));
    }
    let rb = gemv_row_bytes(DType::Ggml(GgmlType::Ptq1_0), k as usize)?;
    if n == 0 {
        return Ok(());
    }
    let q8_bytes = (k as usize / 128) * 160;
    if q8_bytes > kernels.q8_scratch.len() || q8_bytes > 32768 {
        return Err(SynaptixError::Unsupported("blockq_ptq1_swiglu_m1: K exceeds smem"));
    }
    let m = 1u32;
    let total_q8_blocks = k / 32;
    let qgrid = total_q8_blocks.div_ceil(4);
    let mut qbld = stream.launch_builder(&kernels.q8_quant);
    qbld.arg(x).arg(&kernels.q8_scratch).arg(&k).arg(&m).arg(&k);
    unsafe {
        qbld.launch(LaunchConfig { grid_dim: (qgrid, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })
            .map_err(|e| SynaptixError::Cuda(format!("launch quantize_q8_1_syn: {e:?}")))?;
    }
    let lpr = ptq1_lpr(k);
    let grid = n.div_ceil(GEMV_WARPS * (32 / lpr));
    let mut bld = stream.launch_builder(&kernels.ptq1_dp4a_m1_swiglu);
    bld.arg(wg)
        .arg(wu)
        .arg(&kernels.q8_scratch)
        .arg(&mut *out)
        .arg(&n)
        .arg(&k)
        .arg(&rb)
        .arg(&lpr);
    unsafe {
        bld.launch(LaunchConfig {
            grid_dim: (grid, 1, 1),
            block_dim: (GEMV_THREADS, 1, 1),
            shared_mem_bytes: q8_bytes as u32,
        })
        .map_err(|e| SynaptixError::Cuda(format!("launch gemv_ptq1_0_dp4a_m1_swiglu: {e:?}")))?;
    }
    Ok(())
}

pub const GG_BM: usize = 64;
pub(crate) const GG_BN: u32 = 64;
pub(crate) const GG_THREADS: u32 = 128;
