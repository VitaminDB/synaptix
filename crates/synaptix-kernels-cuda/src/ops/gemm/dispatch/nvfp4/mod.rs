use super::mxfp8::{gemv_rows_on, small_m_rows};
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use half::f16;
use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};
use synaptix_core::tensor::quant::QuantWeight;
use synaptix_core::tensor::storage::{CudaBuf, Storage};

use crate::ops::gemm::nvfp4::gemm::{
    gemm_nvfp4_full_cfg_view, GemmNvfp4FullKernels, Nvfp4FullCfg,
};
use crate::ops::gemm::nvfp4::gemm::{
    nvfp4_mma_gemm_shuf_2d_f16_view, nvfp4_mma_gemm_shuf_2dr_f16_view,
    nvfp4_mma_gemm_shuf_f16_view, nvfp4_mma_gemm_shuf_n8_f16_view, Gemm2drConfig,
    Nvfp4MmaGemmShufKernels,
};
use crate::ops::gemm::nvfp4::gemv::{
    nvfp4_mma_gemv_shuf_f16_view, nvfp4_w_repack, Nvfp4MmaGemvShufKernels,
};
use crate::ops::quant::mxfp8::{
    nvfp4_scale_buffer_size, quantize_f16_to_nvfp4_view, Nvfp4QuantKernels,
};
use crate::runtime::wsalloc::WsAlloc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Nvfp4Plan {
    Gemv,
    Reg,
    Coop,
    N8,
    Broadcast,
    Full(Nvfp4FullCfg),
}

impl Nvfp4Plan {
    pub fn name(&self) -> &'static str {
        match self {
            Nvfp4Plan::Gemv => "gemv_shuf",
            Nvfp4Plan::Reg => "2dr",
            Nvfp4Plan::Coop => "2d_coop",
            Nvfp4Plan::N8 => "n8",
            Nvfp4Plan::Broadcast => "4a_broadcast",
            Nvfp4Plan::Full(cfg) => cfg.fname(),
        }
    }
}

#[inline]
fn dr_block(c: Gemm2drConfig) -> (u32, u32) {
    (c.warps_m * c.mu * 16, c.warps_n * c.nu * 8)
}

const DR_CFGS: [Gemm2drConfig; 5] = [
    Gemm2drConfig::R_2X2_M4N8,
    Gemm2drConfig::R_2X2_M4N4,
    Gemm2drConfig::R_4X2_M2N4,
    Gemm2drConfig::R_4X4_M2N2,
    Gemm2drConfig::R_2X2_M2N2,
];

fn fits_2dr(n: u32, batch: u32) -> bool {
    DR_CFGS.iter().any(|&c| {
        let (bm, bn) = dr_block(c);
        n % bm == 0 && batch % bn == 0
    })
}

fn fits_n8(n: u32, batch: u32) -> bool {
    batch % 8 == 0 && n % 64 == 0
}

fn fits_2d(n: u32, batch: u32) -> bool {
    const COOP: [(u32, u32); 5] = [(8, 4), (4, 8), (4, 4), (4, 2), (2, 2)];
    COOP.iter()
        .any(|&(wm, wn)| n % (wm * 16) == 0 && batch % (wn * 8) == 0)
}

const NVFP4_L2_WEIGHT_BYTES: u64 = 24 * 1024 * 1024;

fn pick_nvfp4_full(m: u32, n: u32, k: u32) -> Option<Nvfp4FullCfg> {

    let pick_first = |cands: &[Nvfp4FullCfg]| -> Option<Nvfp4FullCfg> {
        cands.iter().copied().find(|c| c.fits(m, n, k))
    };
    {

        let persist_512 = n > k && m == 512;
        let c = Nvfp4FullCfg::C_128_256_S3_SWZ_ROT;
        if m >= 512 && !persist_512 && c.fits(m, n, k) {
            return Some(c);
        }
    }

    let b64_on = (32..=128).contains(&m) && (n <= k || m <= 96);
    if m < 512 && b64_on {
        if let Some(c) =
            pick_first(&[Nvfp4FullCfg::C_128_64_S4_SWZ, Nvfp4FullCfg::C_128_64_S3_SWZ])
        {
            return Some(c);
        }
    }

    let w_in_sweep = (n as u64) * (k as u64) / 2 <= 40 * 1024 * 1024;
    if (97..=512).contains(&m) && (n <= k || w_in_sweep) {
        let cands: &[Nvfp4FullCfg] = if n > k {

            match m {
                97..=160 => &[
                    Nvfp4FullCfg::C_PERSIST_C256_S4_SWZ,
                    Nvfp4FullCfg::C_128_128_C256_S4_SWZ_DROT,
                    Nvfp4FullCfg::C_128_128_C256_S4_SWZ,
                ],
                161..=320 => &[
                    Nvfp4FullCfg::C_128_256_S3_SWZ_DROT,
                    Nvfp4FullCfg::C_128_256_S3_SWZ_ROT,
                    Nvfp4FullCfg::C_128_128_C256_S4_SWZ,
                ],
                _ => &[
                    Nvfp4FullCfg::C_PERSIST_C256_S4_SWZ,
                    Nvfp4FullCfg::C_128_256_S3_SWZ_DROT,
                    Nvfp4FullCfg::C_128_128_C256_S4_SWZ,
                ],
            }
        } else {

            match m {
                129..=320 => &[
                    Nvfp4FullCfg::C_128_128_C256_S4_SWZ_DROT,
                    Nvfp4FullCfg::C_128_128_C256_S4_SWZ,
                ],
                321..=511 => &[
                    Nvfp4FullCfg::C_128_256_S3_SWZ_DROT,
                    Nvfp4FullCfg::C_128_256_S3_SWZ_ROT,
                    Nvfp4FullCfg::C_128_128_C256_S4_SWZ,
                ],
                _ => &[],
            }
        };
        if let Some(c) = pick_first(cands) {
            return Some(c);
        }
    }

    let weight_fits_l2 = (n as u64) * (k as u64) / 2 <= NVFP4_L2_WEIGHT_BYTES || k > n;

    let candidates: &[Nvfp4FullCfg] = if weight_fits_l2 {
        &[
            Nvfp4FullCfg::C_128_128_C256_S4_SWZ,
            Nvfp4FullCfg::C_128_128_C256_S3_SWZ,
        ]
    } else {
        &[
            Nvfp4FullCfg::C_PERSIST_C256_S4_SWZ,
            Nvfp4FullCfg::C_PERSIST_C256_S3_SWZ,
        ]
    };
    candidates.iter().copied().find(|c| c.fits(m, n, k))
}

pub fn pick_nvfp4(m: u32, n: u32, k: u32) -> Nvfp4Plan {
    if m == 1 {
        return Nvfp4Plan::Gemv;
    }

    if m >= 32 && k % 128 == 0 {
        if let Some(cfg) = pick_nvfp4_full(m, n, k) {
            return Nvfp4Plan::Full(cfg);
        }
    }

    if m <= 64 && n <= 8192 && fits_n8(n, m) {
        Nvfp4Plan::N8
    } else if fits_2dr(n, m) {
        Nvfp4Plan::Reg
    } else if fits_n8(n, m) {
        Nvfp4Plan::N8
    } else if n % 64 == 0 {
        Nvfp4Plan::Broadcast
    } else if fits_2d(n, m) {
        Nvfp4Plan::Coop
    } else {
        Nvfp4Plan::Broadcast
    }
}

#[allow(clippy::too_many_arguments)]
pub fn nvfp4_linear_f16(
    gemm_k: &Nvfp4MmaGemmShufKernels,
    gemv_k: &Nvfp4MmaGemvShufKernels,
    quant_k: &Nvfp4QuantKernels,
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    ordinal: usize,
    x_u8: &CudaSlice<u8>,
    out_u8: &mut CudaSlice<u8>,
    w: &QuantWeight,
    m: u32,
    out_bf16: bool,

    prequant: Option<(&CudaSlice<u8>, &CudaSlice<u8>)>,
) -> Result<Nvfp4Plan> {
    if w.dtype() != DType::NVFP4 {
        return Err(SynaptixError::Unsupported(
            "nvfp4_linear_f16: вес должен быть NVFP4",
        ));
    }
    let n = w.n() as u32;
    let k = w.k() as u32;
    if k % 64 != 0 {
        return Err(SynaptixError::Cuda(format!(
            "nvfp4_linear_f16: K={k} должно быть кратно 64"
        )));
    }
    if m == 0 || n == 0 {
        return Ok(pick_nvfp4(m.max(1), n, k));
    }

    let rows_gemv = prequant.is_none()
        && m > 1
        && m <= small_m_rows()
        && gemv_rows_on()
        && crate::ops::gemm::nvfp4::gemv::gemv_rows_fits(gemv_k, n, k, m);
    if !rows_gemv && prequant.is_none() && m > 1 && m <= small_m_rows() {
        let es = 2usize;
        let (kk, nn) = (k as usize, n as usize);
        let mut plan = None;
        for r in 0..m as usize {
            let mut xr = unsafe { stream.alloc::<u8>(kk * es) }.map_err(|e| SynaptixError::Cuda(format!("nvfp4_linear: строка x: {e:?}")))?;
            stream
                .memcpy_dtod(&x_u8.slice(r * kk * es..(r + 1) * kk * es), &mut xr)
                .map_err(|e| SynaptixError::Cuda(format!("nvfp4_linear: копия строки: {e:?}")))?;
            let mut yr = unsafe { stream.alloc::<u8>(nn * es) }.map_err(|e| SynaptixError::Cuda(format!("nvfp4_linear: строка y: {e:?}")))?;
            plan = Some(nvfp4_linear_f16(gemm_k, gemv_k, quant_k, ctx, stream, ordinal, &xr, &mut yr, w, 1, out_bf16, None)?);
            stream
                .memcpy_dtod(&yr, &mut out_u8.slice_mut(r * nn * es..(r + 1) * nn * es))
                .map_err(|e| SynaptixError::Cuda(format!("nvfp4_linear: копия выхода: {e:?}")))?;
        }
        return Ok(plan.expect("m > 1"));
    }

    let full_direct = m >= 32
        && k % 128 == 0
        && pick_nvfp4_full(m, n, k).map(|c| !c.persistent).unwrap_or(false);
    let m_run = if full_direct || rows_gemv {
        m
    } else if m > 1 {
        if m >= 1280 {
            (m + 255) & !255
        } else if m >= 128 {
            (m + 127) & !127
        } else {
            (m + 15) & !15
        }
    } else {
        m
    };
    let padded = m_run != m;
    let mk_run = (m_run as usize) * (k as usize);
    let mn = (m as usize) * (n as usize);
    let mn_run = (m_run as usize) * (n as usize);

    let owned_self: Option<(CudaSlice<u8>, CudaSlice<u8>)> = if prequant.is_none() {
        let x_view = unsafe { x_u8.transmute::<f16>((m as usize) * (k as usize)) }
            .ok_or_else(|| SynaptixError::Cuda("nvfp4_linear: transmute x→f16".into()))?;

        let mut packed_x = unsafe { stream.ws_alloc::<u8>(mk_run / 2) }
            .map_err(|e| SynaptixError::Cuda(format!("nvfp4_linear: alloc packed_x: {e:?}")))?;
        if padded {
            let mut tail = packed_x.slice_mut((m as usize) * (k as usize) / 2..);
            stream
                .memset_zeros(&mut tail)
                .map_err(|e| SynaptixError::Cuda(format!("nvfp4_linear: zero packed tail: {e:?}")))?;
        }

        let scales_sz = nvfp4_scale_buffer_size(m_run as usize, k as usize);
        let mut scales_x = unsafe { stream.ws_alloc::<u8>(scales_sz) }
            .map_err(|e| SynaptixError::Cuda(format!("nvfp4_linear: alloc scales_x: {e:?}")))?;

        quantize_f16_to_nvfp4_view(quant_k, stream, &x_view, &mut packed_x, &mut scales_x, m, k)?;
        Some((packed_x, scales_x))
    } else {
        None
    };

    let owned_pad_p: Option<CudaSlice<u8>> = match prequant {
        Some((p, _)) if padded => {
            let copy_bytes = p.len().min(mk_run / 2);
            let mut padded_p = unsafe { stream.ws_alloc::<u8>(mk_run / 2) }
                .map_err(|e| SynaptixError::Cuda(format!("nvfp4_linear: alloc padded prequant: {e:?}")))?;
            {
                let mut tail = padded_p.slice_mut(copy_bytes..);
                stream
                    .memset_zeros(&mut tail)
                    .map_err(|e| SynaptixError::Cuda(format!("nvfp4_linear: zero prequant tail: {e:?}")))?;
            }
            stream
                .memcpy_dtod(&p.slice(0..copy_bytes), &mut padded_p.slice_mut(0..copy_bytes))
                .map_err(|e| SynaptixError::Cuda(format!("nvfp4_linear: copy prequant pad: {e:?}")))?;
            Some(padded_p)
        }
        _ => None,
    };
    let (packed_x, scales_x): (&CudaSlice<u8>, &CudaSlice<u8>) = match (&owned_self, &owned_pad_p, prequant) {
        (Some((p, s)), _, _) => (p, s),
        (None, Some(pp), Some((_, s))) => (pp, s),
        (None, None, Some((p, s))) => (p, s),
        _ => return Err(SynaptixError::Cuda("nvfp4_linear: нет источника активации".into())),
    };

    let plan = pick_nvfp4(m_run, n, k);

    let scales_w = w
        .scales()
        .as_cuda()
        .ok_or(SynaptixError::Unsupported(
            "nvfp4_linear: scales W non-cuda",
        ))?
        .slice();

    let mut owned_out: Option<CudaSlice<u8>> = if padded {

        Some(unsafe { stream.ws_alloc::<u8>(mn_run * 2) }
            .map_err(|e| SynaptixError::Cuda(format!("nvfp4_linear: alloc out_pad: {e:?}")))?)
    } else {
        None
    };

    let _expert_pool = w.alloc_guard();
    let shuf_storage = w.shuffled_or_try_init(|| {
        let packed_arc = w.packed_arc().ok_or_else(|| {
            SynaptixError::Cuda("nvfp4_linear: raw W освобождён, shuffled не построить".into())
        })?;
        let raw_w = packed_arc
            .as_cuda()
            .ok_or(SynaptixError::Unsupported(
                "nvfp4_linear: packed W non-cuda",
            ))?
            .slice();
        let nbytes = raw_w.len();
        let buf = stream
            .cache_alloc_zeros::<u8>(nbytes)
            .map_err(|e| SynaptixError::Cuda(format!("nvfp4_linear: alloc shuf W: {e:?}")))?;
        let mut storage = Storage::Cuda(CudaBuf::new(ctx.clone(), stream.clone(), buf, ordinal));
        {
            let shuf = storage
                .as_cuda_mut()
                .ok_or(SynaptixError::Unsupported(
                    "nvfp4_linear: shuf storage non-cuda",
                ))?
                .slice_mut();
            nvfp4_w_repack(gemv_k, stream, raw_w, shuf, n, k)?;
        }
        Ok(Arc::new(storage))
    })?;
    drop(_expert_pool);

    w.release_packed();
    let shuf_w = shuf_storage
        .as_cuda()
        .ok_or(SynaptixError::Unsupported("nvfp4_linear: shuf W non-cuda"))?
        .slice();
    {
        let mut out_view = if let Some(op) = owned_out.as_mut() {
            unsafe { op.transmute_mut::<f16>(mn_run) }
        } else {
            unsafe { out_u8.transmute_mut::<f16>(mn) }
        }
        .ok_or_else(|| SynaptixError::Cuda("nvfp4_linear: transmute out→f16".into()))?;
        if rows_gemv {
            crate::ops::gemm::nvfp4::gemv::nvfp4_mma_gemv_shuf_rows_f16_view(
                gemv_k, stream, shuf_w, scales_w, packed_x, scales_x, &mut out_view, n, k, m,
            )?;
            return Ok(Nvfp4Plan::Gemv);
        }
        match plan {
            Nvfp4Plan::Gemv => nvfp4_mma_gemv_shuf_f16_view(
                gemv_k, stream, shuf_w, scales_w, packed_x, scales_x, &mut out_view, n, k,
            )?,
            Nvfp4Plan::Reg => nvfp4_mma_gemm_shuf_2dr_f16_view(
                gemm_k, stream, shuf_w, scales_w, packed_x, scales_x, &mut out_view, n, k, m_run,
            )?,
            Nvfp4Plan::Coop => nvfp4_mma_gemm_shuf_2d_f16_view(
                gemm_k, stream, shuf_w, scales_w, packed_x, scales_x, &mut out_view, n, k, m_run,
            )?,
            Nvfp4Plan::N8 => nvfp4_mma_gemm_shuf_n8_f16_view(
                gemm_k, stream, shuf_w, scales_w, packed_x, scales_x, &mut out_view, n, k, m_run,
            )?,
            Nvfp4Plan::Broadcast => nvfp4_mma_gemm_shuf_f16_view(
                gemm_k, stream, shuf_w, scales_w, packed_x, scales_x, &mut out_view, n, k, m_run,
            )?,
            Nvfp4Plan::Full(cfg) => {
                let full_k = if out_bf16 {
                    GemmNvfp4FullKernels::for_context_bf16(ctx)?
                } else {
                    GemmNvfp4FullKernels::for_context(ctx)?
                };
                gemm_nvfp4_full_cfg_view(
                    &full_k, stream, shuf_w, scales_w, packed_x, scales_x, &mut out_view, n, k,
                    m_run, cfg,
                )?
            }
        }
    }

    if let Some(op) = owned_out.as_ref() {
        let bytes = mn * 2;
        stream
            .memcpy_dtod(&op.slice(0..bytes), &mut out_u8.slice_mut(0..bytes))
            .map_err(|e| SynaptixError::Cuda(format!("nvfp4_linear: copy out_pad: {e:?}")))?;
    }

    Ok(plan)
}

pub fn nvfp4_act_buffer_sizes(m: usize, k: usize) -> (usize, usize) {
    (m * k / 2, nvfp4_scale_buffer_size(m, k))
}

pub fn nvfp4_quantize_act(
    quant_k: &Nvfp4QuantKernels,
    stream: &Arc<CudaStream>,
    x_u8: &CudaSlice<u8>,
    x_off_bytes: usize,
    packed_out: &mut CudaSlice<u8>,
    scales_out: &mut CudaSlice<u8>,
    m: u32,
    k: u32,
) -> Result<()> {
    let mk = (m as usize) * (k as usize);
    let x_view = unsafe { x_u8.slice(x_off_bytes..x_off_bytes + mk * 2).transmute::<f16>(mk) }
        .ok_or_else(|| SynaptixError::Cuda("nvfp4_quantize_act: transmute x→f16".into()))?;
    quantize_f16_to_nvfp4_view(quant_k, stream, &x_view, packed_out, scales_out, m, k)
}
