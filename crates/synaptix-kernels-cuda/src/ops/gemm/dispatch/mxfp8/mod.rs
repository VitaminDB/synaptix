use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use half::f16;
use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};
use synaptix_core::tensor::quant::QuantWeight;

use crate::ops::gemm::mxfp8::gemm::{gemm_mxfp8, GemmMxFp8Kernels};
use crate::ops::quant::mxfp8::Mxfp8QuantKernels;
use crate::runtime::wsalloc::WsAlloc;

#[allow(clippy::too_many_arguments)]
struct Mxfp8Scratch {
    xq: CudaSlice<u8>,
    sa: CudaSlice<u8>,
}

static MXFP8_SCRATCH: OnceLock<Mutex<HashMap<usize, Mxfp8Scratch>>> = OnceLock::new();

fn with_mxfp8_scratch<R>(
    stream: &Arc<CudaStream>,
    ordinal: usize,
    xq_need: usize,
    sa_need: usize,
    f: impl FnOnce(&mut CudaSlice<u8>, &mut CudaSlice<u8>) -> Result<R>,
) -> Result<R> {
    let cache = MXFP8_SCRATCH.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = cache
        .lock()
        .map_err(|_| SynaptixError::Cuda("mxfp8 scratch: poisoned".into()))?;
    let slot = guard.entry(ordinal);
    let entry = match slot {
        std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
        std::collections::hash_map::Entry::Vacant(e) => {
            let xq = stream
                .cache_alloc_zeros::<u8>(xq_need.max(1))
                .map_err(|e| SynaptixError::Cuda(format!("mxfp8: alloc xq scratch: {e:?}")))?;
            let sa = stream
                .cache_alloc_zeros::<u8>(sa_need.max(1))
                .map_err(|e| SynaptixError::Cuda(format!("mxfp8: alloc sa scratch: {e:?}")))?;
            e.insert(Mxfp8Scratch { xq, sa })
        }
    };
    if entry.xq.len() < xq_need {
        entry.xq = stream
            .cache_alloc_zeros::<u8>(xq_need)
            .map_err(|e| SynaptixError::Cuda(format!("mxfp8: grow xq scratch: {e:?}")))?;
    }
    if entry.sa.len() < sa_need {
        entry.sa = stream
            .cache_alloc_zeros::<u8>(sa_need)
            .map_err(|e| SynaptixError::Cuda(format!("mxfp8: grow sa scratch: {e:?}")))?;
    }
    let Mxfp8Scratch { xq, sa } = entry;
    f(xq, sa)
}

pub fn clear_mxfp8_scratch() -> usize {
    let mut freed = 0usize;
    if let Some(c) = MXFP8_SCRATCH.get() {
        if let Ok(mut g) = c.try_lock() {
            for s in g.values() {
                freed += s.xq.len() + s.sa.len();
            }
            g.clear();
        }
    }
    if let Some(c) = MXFP8_DEQ_SCRATCH.get() {
        if let Ok(mut g) = c.try_lock() {
            for s in g.values() {
                freed += s.w.len() + s.ws.len() + s.y.len();
            }
            g.clear();
        }
    }
    freed
}

pub fn mxfp6_linear(
    qk: &Mxfp8QuantKernels,
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    x_u8: &CudaSlice<u8>,
    out_u8: &mut CudaSlice<u8>,
    w: &QuantWeight,
    m: u32,
    bf16: bool,
) -> Result<()> {
    let n = w.n() as u32;
    let k = w.k() as u32;
    if k % 32 != 0 {
        return Err(SynaptixError::Cuda(format!(
            "mxfp6_linear: K={k} должно быть кратно 32"
        )));
    }
    let gk = if bf16 {
        crate::ops::gemm::mxfp6::GemmMxFp6Kernels::for_context_bf16(ctx)?
    } else {
        crate::ops::gemm::mxfp6::GemmMxFp6Kernels::for_context(ctx)?
    };
    let packed_arc = w
        .packed_arc()
        .ok_or_else(|| SynaptixError::Cuda("mxfp6: packed W освобождён".into()))?;
    let w_packed = packed_arc
        .as_cuda()
        .ok_or(SynaptixError::Unsupported("mxfp6: packed non-cuda"))?
        .slice();
    let w_scales = w
        .scales()
        .as_cuda()
        .ok_or(SynaptixError::Unsupported("mxfp6: scales non-cuda"))?
        .slice();
    let (m_us, k_us) = (m as usize, k as usize);
    let xq_need = m_us * k_us;
    let sa_need = m_us * (k_us / 32);
    with_mxfp8_scratch(stream, ctx.ordinal(), xq_need, sa_need, |xq, sa| {
        {
            let x_view = unsafe { x_u8.transmute::<f16>(m_us * k_us) }
                .ok_or_else(|| SynaptixError::Cuda("mxfp6: transmute x→f16".into()))?;
            crate::ops::quant::mxfp8::mxfp8_quant_natural(qk, stream, &x_view, xq, sa, m, k)?;
        }
        crate::ops::gemm::mxfp6::gemm_mxfp6_u8(&gk, stream, xq, w_packed, sa, w_scales, out_u8, m, n, k)
    })
}

pub fn mxfp6_linear_prequant(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    xq: &CudaSlice<u8>,
    sa: &CudaSlice<u8>,
    out_u8: &mut CudaSlice<u8>,
    w: &QuantWeight,
    m: u32,
    out_bf16: bool,
) -> Result<()> {
    let n = w.n() as u32;
    let k = w.k() as u32;
    let gk = if out_bf16 {
        crate::ops::gemm::mxfp6::GemmMxFp6Kernels::for_context_bf16(ctx)?
    } else {
        crate::ops::gemm::mxfp6::GemmMxFp6Kernels::for_context(ctx)?
    };
    let packed_arc = w
        .packed_arc()
        .ok_or_else(|| SynaptixError::Cuda("mxfp6 prequant: packed W освобождён".into()))?;
    let w_packed = packed_arc
        .as_cuda()
        .ok_or(SynaptixError::Unsupported("mxfp6 prequant: packed non-cuda"))?
        .slice();
    let w_scales = w
        .scales()
        .as_cuda()
        .ok_or(SynaptixError::Unsupported("mxfp6 prequant: scales non-cuda"))?
        .slice();
    crate::ops::gemm::mxfp6::gemm_mxfp6_u8(&gk, stream, xq, w_packed, sa, w_scales, out_u8, m, n, k)
}

pub fn mxfp8_linear_tiled(
    qk: &Mxfp8QuantKernels,
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    x_u8: &CudaSlice<u8>,
    out_u8: &mut CudaSlice<u8>,
    w: &QuantWeight,
    m: u32,
    bf16: bool,
) -> Result<bool> {
    mxfp8_linear_tiled_n(qk, ctx, stream, x_u8, out_u8, w, m, w.n() as u32, bf16)
}

#[allow(clippy::too_many_arguments)]

fn mxfp8_rot_k_align() -> u32 {
    128
}

fn tiled_shape_ok(n: u32, k: u32) -> bool {
    n % 128 == 0 && k % 128 == 0 && k >= 256
}

pub fn mxfp8_linear_tiled_n(
    qk: &Mxfp8QuantKernels,
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    x_u8: &CudaSlice<u8>,
    out_u8: &mut CudaSlice<u8>,
    w: &QuantWeight,
    m: u32,
    n: u32,

    bf16: bool,
) -> Result<bool> {
    let k = w.k() as u32;
    let m_pad = (m + 127) & !127;
    if !tiled_shape_ok(n, k) {
        return Ok(false);
    }
    let k_us = k as usize;

    let gk = match if bf16 { GemmMxFp8Kernels::for_context_bf16(ctx) } else { GemmMxFp8Kernels::for_context(ctx) } {
        Ok(gk) => gk,
        Err(SynaptixError::Unsupported(_)) => return Ok(false),
        Err(e) => return Err(e),
    };

    let packed_arc = w
        .packed_arc()
        .ok_or_else(|| SynaptixError::Cuda("mxfp8: packed W освобождён".into()))?;
    let w_packed = packed_arc
        .as_cuda()
        .ok_or(SynaptixError::Unsupported("mxfp8: packed non-cuda"))?
        .slice();
    let w_scales = w
        .scales()
        .as_cuda()
        .ok_or(SynaptixError::Unsupported("mxfp8: scales non-cuda"))?
        .slice();

    let (m_us, mp_us) = (m as usize, m_pad as usize);
    let aligned = m == m_pad;
    let use_rot = k % mxfp8_rot_k_align() == 0 && k / 128 >= 2;

    let scratch_rows = if use_rot { m_us } else { mp_us };
    let xq_need = scratch_rows * k_us;
    let sa_need = scratch_rows * k_us / 32;
    with_mxfp8_scratch(stream, ctx.ordinal(), xq_need, sa_need, |xq, sa| {
        {
            let x_view = unsafe { x_u8.transmute::<f16>(m_us * k_us) }
                .ok_or_else(|| SynaptixError::Cuda("mxfp8: transmute x→f16".into()))?;
            crate::ops::quant::mxfp8::mxfp8_quant_natural(qk, stream, &x_view, xq, sa, m, k)?;
        }
        if !use_rot && !aligned {
            let mut xq_tail = xq.slice_mut(m_us * k_us..xq_need);
            stream
                .memset_zeros(&mut xq_tail)
                .map_err(|e| SynaptixError::Cuda(format!("mxfp8: zero xq tail: {e:?}")))?;
            let mut sa_tail = sa.slice_mut(m_us * k_us / 32..sa_need);
            stream
                .memset_zeros(&mut sa_tail)
                .map_err(|e| SynaptixError::Cuda(format!("mxfp8: zero sa tail: {e:?}")))?;
        }

        run_mxfp8_gemm(&gk, stream, xq, w_packed, sa, w_scales, out_u8, m, m_pad, n, k, use_rot, aligned)
    })
}

pub fn mxfp8_linear_prequant(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    xq: &CudaSlice<u8>,
    sa: &CudaSlice<u8>,
    out_u8: &mut CudaSlice<u8>,
    w: &QuantWeight,
    m: u32,
    out_bf16: bool,
) -> Result<()> {
    let n = w.n() as u32;
    let k = w.k() as u32;
    let use_rot = n % 128 == 0 && k % mxfp8_rot_k_align() == 0 && k / 128 >= 2;
    let gk = if out_bf16 { GemmMxFp8Kernels::for_context_bf16(ctx)? } else { GemmMxFp8Kernels::for_context(ctx)? };
    if !use_rot {

        if !tiled_shape_ok(n, k) {
            return Err(SynaptixError::Unsupported("mxfp8 prequant: форма вне tiled-ядер"));
        }
        let (m_us, k_us) = (m as usize, k as usize);
        let m_pad = (m + 127) & !127;
        let mp_us = m_pad as usize;
        let packed_arc = w.packed_arc().ok_or_else(|| SynaptixError::Cuda("mxfp8 prequant: packed W освобождён".into()))?;
        let w_packed = packed_arc.as_cuda().ok_or(SynaptixError::Unsupported("mxfp8 prequant: packed non-cuda"))?.slice();
        let w_scales = w.scales().as_cuda().ok_or(SynaptixError::Unsupported("mxfp8 prequant: scales non-cuda"))?.slice();
        return with_mxfp8_scratch(stream, ctx.ordinal(), mp_us * k_us, mp_us * k_us / 32, |xp, sp| {
            let copy = |src: &CudaSlice<u8>, dst: &mut CudaSlice<u8>, len: usize, total: usize| -> Result<()> {
                stream
                    .memcpy_dtod(&src.slice(0..len), &mut dst.slice_mut(0..len))
                    .map_err(|e| SynaptixError::Cuda(format!("mxfp8 prequant: copy: {e:?}")))?;
                if total > len {
                    stream
                        .memset_zeros(&mut dst.slice_mut(len..total))
                        .map_err(|e| SynaptixError::Cuda(format!("mxfp8 prequant: zero tail: {e:?}")))?;
                }
                Ok(())
            };
            copy(xq, xp, m_us * k_us, mp_us * k_us)?;
            copy(sa, sp, m_us * k_us / 32, mp_us * k_us / 32)?;
            run_mxfp8_gemm(&gk, stream, xp, w_packed, sp, w_scales, out_u8, m, m_pad, n, k, false, m == m_pad)
        })
        .map(|_| ());
    }
    let packed_arc = w
        .packed_arc()
        .ok_or_else(|| SynaptixError::Cuda("mxfp8 prequant: packed W освобождён".into()))?;
    let w_packed = packed_arc
        .as_cuda()
        .ok_or(SynaptixError::Unsupported("mxfp8 prequant: packed non-cuda"))?
        .slice();
    let w_scales = w
        .scales()
        .as_cuda()
        .ok_or(SynaptixError::Unsupported("mxfp8 prequant: scales non-cuda"))?
        .slice();
    let (m_us, n_us) = (m as usize, n as usize);
    let mut out_view = unsafe { out_u8.transmute_mut::<f16>(m_us * n_us) }
        .ok_or_else(|| SynaptixError::Cuda("mxfp8 prequant: transmute out→f16".into()))?;
    crate::ops::gemm::mxfp8::gemm::gemm_mxfp8_rot(
        &gk, stream, xq, w_packed, sa, w_scales, &mut out_view, m, n, k, true,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_mxfp8_gemm(
    gk: &GemmMxFp8Kernels,
    stream: &Arc<CudaStream>,
    xq: &CudaSlice<u8>,
    w_packed: &CudaSlice<u8>,
    sa: &CudaSlice<u8>,
    w_scales: &CudaSlice<u8>,
    out_u8: &mut CudaSlice<u8>,
    m: u32,
    m_pad: u32,
    n: u32,
    k: u32,
    use_rot: bool,
    aligned: bool,
) -> Result<bool> {
    let (m_us, n_us, mp_us) = (m as usize, n as usize, m_pad as usize);

    if use_rot {
        let mut out_view = unsafe { out_u8.transmute_mut::<f16>(m_us * n_us) }
            .ok_or_else(|| SynaptixError::Cuda("mxfp8: transmute out→f16".into()))?;
        crate::ops::gemm::mxfp8::gemm::gemm_mxfp8_rot(
            &gk, stream, &xq, w_packed, &sa, w_scales, &mut out_view, m, n, k, true,
        )?;
    } else if aligned {
        let mut out_view = unsafe { out_u8.transmute_mut::<f16>(m_us * n_us) }
            .ok_or_else(|| SynaptixError::Cuda("mxfp8: transmute out→f16".into()))?;
        gemm_mxfp8(&gk, stream, &xq, w_packed, &sa, w_scales, &mut out_view, m_pad, n, k)?;
    } else {
        let mut y = unsafe { stream.ws_alloc::<f16>(mp_us * n_us) }
            .map_err(|e| SynaptixError::Cuda(format!("mxfp8: alloc y: {e:?}")))?;
        gemm_mxfp8(&gk, stream, &xq, w_packed, &sa, w_scales, &mut y.slice_mut(0..mp_us * n_us), m_pad, n, k)?;
        let mut out_view = unsafe { out_u8.transmute_mut::<f16>(m_us * n_us) }
            .ok_or_else(|| SynaptixError::Cuda("mxfp8: transmute out→f16".into()))?;
        let y_src = y.slice(0..m_us * n_us);
        stream
            .memcpy_dtod(&y_src, &mut out_view)
            .map_err(|e| SynaptixError::Cuda(format!("mxfp8: copy out: {e:?}")))?;
    }
    Ok(true)
}

struct Mxfp8DeqScratch {
    w: CudaSlice<u8>,
    ws: CudaSlice<u8>,
    y: CudaSlice<u8>,
}

static MXFP8_DEQ_SCRATCH: OnceLock<Mutex<HashMap<usize, Mxfp8DeqScratch>>> = OnceLock::new();

fn with_mxfp8_deq_scratch_ws<R>(
    stream: &Arc<CudaStream>,
    ordinal: usize,
    w_need: usize,
    ws_need: usize,
    y_need: usize,
    f: impl FnOnce(&mut CudaSlice<u8>, &mut CudaSlice<u8>, &mut CudaSlice<u8>) -> Result<R>,
) -> Result<R> {
    let cache = MXFP8_DEQ_SCRATCH.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = cache
        .lock()
        .map_err(|_| SynaptixError::Cuda("mxfp8 deq scratch: poisoned".into()))?;
    let entry = match guard.entry(ordinal) {
        std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
        std::collections::hash_map::Entry::Vacant(e) => {
            let w = unsafe { stream.cache_alloc_uninit::<u8>(w_need.max(1)) }
                .map_err(|e| SynaptixError::Cuda(format!("mxfp8 deq: alloc W: {e:?}")))?;
            let ws = unsafe { stream.cache_alloc_uninit::<u8>(ws_need.max(1)) }
                .map_err(|e| SynaptixError::Cuda(format!("mxfp8 deq: alloc WS: {e:?}")))?;
            let y = unsafe { stream.cache_alloc_uninit::<u8>(y_need.max(1)) }
                .map_err(|e| SynaptixError::Cuda(format!("mxfp8 deq: alloc Y: {e:?}")))?;
            e.insert(Mxfp8DeqScratch { w, ws, y })
        }
    };
    if entry.w.len() < w_need {
        entry.w = unsafe { stream.cache_alloc_uninit::<u8>(w_need) }
            .map_err(|e| SynaptixError::Cuda(format!("mxfp8 deq: grow W: {e:?}")))?;
    }
    if entry.ws.len() < ws_need {
        entry.ws = unsafe { stream.cache_alloc_uninit::<u8>(ws_need) }
            .map_err(|e| SynaptixError::Cuda(format!("mxfp8 deq: grow WS: {e:?}")))?;
    }
    if entry.y.len() < y_need {
        entry.y = unsafe { stream.cache_alloc_uninit::<u8>(y_need) }
            .map_err(|e| SynaptixError::Cuda(format!("mxfp8 deq: grow Y: {e:?}")))?;
    }
    let Mxfp8DeqScratch { w, ws, y } = entry;
    f(w, ws, y)
}

fn with_mxfp8_deq_scratch<R>(
    stream: &Arc<CudaStream>,
    ordinal: usize,
    w_need: usize,
    y_need: usize,
    f: impl FnOnce(&mut CudaSlice<u8>, &mut CudaSlice<u8>) -> Result<R>,
) -> Result<R> {
    with_mxfp8_deq_scratch_ws(stream, ordinal, w_need, 1, y_need, |w, _ws, y| f(w, y))
}

fn mxfp8_deq_budget_bytes() -> usize {
    64 * 1024 * 1024
}

pub fn mxfp8_linear_dequant_fallback(
    qk: &Mxfp8QuantKernels,
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    x_u8: &CudaSlice<u8>,
    out_u8: &mut CudaSlice<u8>,
    w: &QuantWeight,
    m: u32,
) -> Result<()> {
    use crate::ops::gemm::dense::bf16::{
        best_gemm_f16tn_linear_u8, copy_2d_bytes, BestGemmBf16Kernels,
    };
    use crate::ops::quant::mxfp8::mxfp8_dequant_f16;

    let n = w.n() as u32;
    let k = w.k() as u32;
    let (m_us, n_us, k_us) = (m as usize, n as usize, k as usize);
    let row_bytes = k_us * 2;
    if k % 32 != 0 {
        return Err(SynaptixError::Cuda(format!(
            "mxfp8 fallback: K={k} должно быть кратно 32"
        )));
    }

    let has_mma = crate::runtime::caps::DeviceCaps::for_context(ctx).mxfp8_mma();
    let n_head = if has_mma && tiled_shape_ok(128, k) { n - n % 128 } else { 0 };
    let rest = n - n_head;
    let chunk = if rest == 0 {
        0
    } else {
        ((mxfp8_deq_budget_bytes() / row_bytes.max(1)).max(1) as u32).min(rest)
    };
    let y_need = m_us * (n_head.max(chunk) as usize) * 2;
    let w_need = (chunk as usize) * row_bytes;

    with_mxfp8_deq_scratch(stream, ctx.ordinal(), w_need, y_need, |w_f16, y| {
        if n_head > 0 {
            if !mxfp8_linear_tiled_n(qk, ctx, stream, x_u8, y, w, m, n_head, false)? {
                return Err(SynaptixError::Cuda(format!(
                    "mxfp8 fallback: голова {n_head}×{k} не взялась tiled-ядром"
                )));
            }
            let head_bytes = (n_head as usize) * 2;
            copy_2d_bytes(stream, y, out_u8, m, head_bytes, head_bytes, n_us * 2, 0)?;
        }
        if rest > 0 {
            let bk = BestGemmBf16Kernels::for_context(ctx)?;
            let packed_arc = w.packed_arc().ok_or_else(|| {
                SynaptixError::Cuda("mxfp8 fallback: packed W освобождён".into())
            })?;
            let w_packed = packed_arc
                .as_cuda()
                .ok_or(SynaptixError::Unsupported("mxfp8 fallback: packed non-cuda"))?
                .slice();
            let w_scales = w
                .scales()
                .as_cuda()
                .ok_or(SynaptixError::Unsupported("mxfp8 fallback: scales non-cuda"))?
                .slice();
            let sc_row = k_us / 32;
            let mut n0 = n_head;
            while n0 < n {
                let cn = chunk.min(n - n0);
                let (o, cn_us) = (n0 as usize, cn as usize);
                {
                    let p = w_packed.slice(o * k_us..(o + cn_us) * k_us);
                    let sc = w_scales.slice(o * sc_row..(o + cn_us) * sc_row);
                    let mut wv = unsafe { w_f16.transmute_mut::<f16>(cn_us * k_us) }
                        .ok_or_else(|| {
                            SynaptixError::Cuda("mxfp8 fallback: transmute W→f16".into())
                        })?;
                    mxfp8_dequant_f16(qk, stream, &p, &sc, &mut wv, cn, k)?;
                }
                best_gemm_f16tn_linear_u8(&bk, stream, w_f16, x_u8, y, cn, k, m, None, None)?;
                copy_2d_bytes(stream, y, out_u8, m, cn_us * 2, cn_us * 2, n_us * 2, o * 2)?;
                n0 += cn;
            }
        }
        Ok(())
    })
}

pub fn quant_linear_generic(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    x_u8: &CudaSlice<u8>,
    out_u8: &mut CudaSlice<u8>,
    w: &QuantWeight,
    m: u32,
    bf16: bool,
) -> Result<()> {
    use crate::ops::gemm::dense::bf16::{
        best_gemm_bf16_linear_u8, best_gemm_f16tn_linear_u8, copy_2d_bytes, BestGemmBf16Kernels,
    };
    use crate::ops::quant::blockq::{
        blockq_dequant_band_syn, blockq_dequant_raw, blockq_gemv, BlockqDequantKernels, BlockqGemvKernels,
        GEMV_MAX_M,
    };

    let dtype = w.dtype();
    let n = w.n() as u32;
    let k = w.k() as u32;
    let (m_us, n_us, k_us) = (m as usize, n as usize, k as usize);
    if k % 32 != 0 {
        return Err(SynaptixError::Unsupported("quant_linear_generic: K должно быть кратно 32"));
    }
    let packed_arc = w
        .packed_arc()
        .ok_or(SynaptixError::Unsupported("quant_linear_generic: packed W освобождён (перемешанная копия без FP4 MMA не читается)"))?;
    let packed = packed_arc
        .as_cuda()
        .ok_or(SynaptixError::Unsupported("quant_linear_generic: packed non-cuda"))?
        .slice();
    let scales_st = w.scales_opt();
    let scales = match scales_st {
        Some(s) => s
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("quant_linear_generic: scales non-cuda"))?
            .slice(),
        None => packed,
    };
    let is_syn = matches!(dtype, DType::NVFP4 | DType::MXFP8);
    if is_syn && scales_st.is_none() {
        return Err(SynaptixError::Unsupported("quant_linear_generic: у NVFP4/MXFP8 нет масштабов"));
    }

    if m_us <= GEMV_MAX_M {
        let gk = if bf16 { BlockqGemvKernels::for_context_bf16(ctx)? } else { BlockqGemvKernels::for_context(ctx)? };
        let mut out_v = out_u8.as_view_mut();
        return blockq_gemv(&gk, stream, dtype, &packed.as_view(), &scales.as_view(), &x_u8.as_view(), &mut out_v, n, k, m, k, n);
    }

    if dtype == DType::Ggml(synaptix_core::quant::GgmlType::Ptq1_0)
        && tiled_shape_ok(n, k)
        && crate::runtime::caps::DeviceCaps::for_context(ctx).mxfp8_mma()
    {
        let qk = if bf16 {
            Mxfp8QuantKernels::for_context_bf16(ctx)?
        } else {
            Mxfp8QuantKernels::for_context(ctx)?
        };
        let xq_need = m_us * k_us;
        let sa_need = xq_need / 32;
        return with_mxfp8_scratch(stream, ctx.ordinal(), xq_need, sa_need, |xq, sa| {
            {
                let x_view = unsafe { x_u8.transmute::<f16>(m_us * k_us) }
                    .ok_or_else(|| SynaptixError::Cuda("ptq1_0 mxfp8: transmute x".into()))?;
                crate::ops::quant::mxfp8::mxfp8_quant_natural(&qk, stream, &x_view, xq, sa, m, k)?;
            }
            ptq1_0_linear_prequant(ctx, stream, xq, sa, out_u8, w, m, bf16)
        });
    }

    let dk = if bf16 { BlockqDequantKernels::for_context_bf16(ctx)? } else { BlockqDequantKernels::for_context(ctx)? };
    let bk = BestGemmBf16Kernels::for_context(ctx)?;
    let row_bytes = k_us * 2;
    let chunk = ((mxfp8_deq_budget_bytes() / row_bytes.max(1)).max(1) as u32).min(n);
    let single_chunk = chunk >= n;
    let w_need = chunk as usize * row_bytes;
    let y_need = if single_chunk { 1 } else { m_us * chunk as usize * 2 };
    let blob_rb = if is_syn { 0 } else {
        synaptix_core::quant::block_row_bytes(dtype, k_us)
            .ok_or(SynaptixError::Unsupported("quant_linear_generic: K не кратен блоку формата"))?
    };
    with_mxfp8_deq_scratch(stream, ctx.ordinal(), w_need, y_need, |w_deq, y| {
        let mut n0 = 0u32;
        while n0 < n {
            let cn = chunk.min(n - n0);
            let (o, cn_us) = (n0 as usize, cn as usize);
            {
                let mut wv = w_deq.as_view_mut();
                if is_syn {
                    blockq_dequant_band_syn(&dk, stream, dtype, &packed.as_view(), &scales.as_view(), &mut wv, cn, k, n0)?;
                } else {
                    let band = packed.slice(o * blob_rb..(o + cn_us) * blob_rb);
                    blockq_dequant_raw(&dk, stream, dtype, &band, &mut wv, cn, k)?;
                }
            }
            let dst_buf: &mut CudaSlice<u8> = if single_chunk { out_u8 } else { y };
            if bf16 {
                best_gemm_bf16_linear_u8(&bk, stream, w_deq, x_u8, dst_buf, cn, k, m, None, None)?;
            } else {
                best_gemm_f16tn_linear_u8(&bk, stream, w_deq, x_u8, dst_buf, cn, k, m, None, None)?;
            }
            if !single_chunk {
                copy_2d_bytes(stream, y, out_u8, m, cn_us * 2, cn_us * 2, n_us * 2, o * 2)?;
            }
            n0 += cn;
        }
        Ok(())
    })
}

pub fn ptq1_0_linear_prequant(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    xq: &CudaSlice<u8>,
    sa: &CudaSlice<u8>,
    out_u8: &mut CudaSlice<u8>,
    w: &QuantWeight,
    m: u32,
    bf16: bool,
) -> Result<()> {
    use crate::ops::gemm::dense::bf16::copy_2d_bytes;
    use crate::ops::quant::blockq::BlockqDequantKernels;

    let n = w.n() as u32;
    let k = w.k() as u32;
    let (m_us, n_us, k_us) = (m as usize, n as usize, k as usize);
    if !tiled_shape_ok(n, k) || !crate::runtime::caps::DeviceCaps::for_context(ctx).mxfp8_mma() {
        return Err(SynaptixError::Unsupported("ptq1_0_linear_prequant: shape or device unsupported"));
    }
    let packed_arc = w
        .packed_arc()
        .ok_or(SynaptixError::Unsupported("ptq1_0_linear_prequant: packed W missing"))?;
    let packed = packed_arc
        .as_cuda()
        .ok_or(SynaptixError::Unsupported("ptq1_0_linear_prequant: packed non-cuda"))?
        .slice();
    let gk = if bf16 {
        GemmMxFp8Kernels::for_context_bf16(ctx)?
    } else {
        GemmMxFp8Kernels::for_context(ctx)?
    };
    let dk = BlockqDequantKernels::for_context(ctx)?;
    let blob_rb = synaptix_core::quant::block_row_bytes(w.dtype(), k_us)
        .ok_or(SynaptixError::Unsupported("ptq1_0_linear_prequant: K not multiple of ptq1_0 block"))?;
    let budget = 128 * 1024 * 1024usize;
    let max_rows = ((budget / k_us.max(1)) & !127).max(128) as u32;
    let chunk = max_rows.min(n);
    let single_chunk = chunk >= n;
    let w_need = (chunk as usize) * k_us;
    let ws_need = w_need / 32;
    let y_need = if single_chunk { 1 } else { m_us * (chunk as usize) * 2 };
    with_mxfp8_deq_scratch_ws(stream, ctx.ordinal(), w_need, ws_need, y_need, |w_fp8, w_sc, y| {
        let mut n0 = 0u32;
        while n0 < n {
            let cn = chunk.min(n - n0);
            let (o, cn_us) = (n0 as usize, cn as usize);
            {
                let band = packed.slice(o * blob_rb..(o + cn_us) * blob_rb);
                let mut wf_v = w_fp8.as_view_mut();
                let mut ws_v = w_sc.as_view_mut();
                crate::ops::quant::blockq::blockq_dequant_ptq1_0_mxfp8(
                    &dk, stream, &band, &mut wf_v, &mut ws_v, cn, k,
                )?;
            }
            if single_chunk {
                let mut out_v = unsafe { out_u8.transmute_mut::<f16>(m_us * n_us) }
                    .ok_or_else(|| SynaptixError::Cuda("ptq1_0 mxfp8: transmute out".into()))?;
                crate::ops::gemm::mxfp8::gemm::gemm_mxfp8_rot(
                    &gk, stream, xq, w_fp8, sa, w_sc, &mut out_v, m, cn, k, true,
                )?;
            } else {
                let mut y_v = unsafe { y.transmute_mut::<f16>(m_us * cn_us) }
                    .ok_or_else(|| SynaptixError::Cuda("ptq1_0 mxfp8: transmute y".into()))?;
                crate::ops::gemm::mxfp8::gemm::gemm_mxfp8_rot(
                    &gk, stream, xq, w_fp8, sa, w_sc, &mut y_v, m, cn, k, true,
                )?;
                copy_2d_bytes(stream, y, out_u8, m, cn_us * 2, cn_us * 2, n_us * 2, o * 2)?;
            }
            n0 += cn;
        }
        Ok(())
    })
}

pub(crate) fn gemv_rows_on() -> bool {
    true
}

pub(crate) fn small_m_rows() -> u32 {
    4
}
