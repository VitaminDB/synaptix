use std::sync::Arc;

use cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use half::bf16;
use synaptix_core::error::{Result, SynaptixError};

use crate::runtime::wsalloc::WsAlloc;

const BM: u32 = 128;
const BN: u32 = 128;
const BK: u32 = 16;
const WARP_TILE_K: u32 = 2;
const THREADS: u32 = 256;
const SWIZZLE_STRIDE: u32 = 2048;

use super::config::*;
#[allow(clippy::too_many_arguments)]
pub fn best_gemm_bf16_cfg(
    kernels: &BestGemmBf16Kernels,
    stream: &Arc<CudaStream>,
    x: &CudaSlice<bf16>,
    w: &CudaSlice<bf16>,
    y: &mut CudaSlice<bf16>,
    m: u32,
    n: u32,
    k: u32,
    cfg: Bf16Config,
) -> Result<()> {
    if k % (BK * WARP_TILE_K) != 0 {
        return Err(SynaptixError::Cuda(format!(
            "best_gemm_bf16: K={k} must be multiple of {}",
            BK * WARP_TILE_K
        )));
    }
    if m == 0 || n == 0 {
        return Ok(());
    }
    let partial = m % cfg.bm != 0 || n % cfg.bn != 0;
    let (kfn, run_cfg) = if partial {
        (
            kernels
                .fnref_part()
                .ok_or_else(|| SynaptixError::Cuda("best_gemm_bf16: нет part-ядра".into()))?,
            Bf16Config::S3,
        )
    } else {
        (
            kernels.fnref(cfg).ok_or_else(|| {
                SynaptixError::Cuda(format!("best_gemm_bf16: нет ядра для {cfg:?}"))
            })?,
            cfg,
        )
    };
    let launch = launch_for(m, n, partial, run_cfg.smem_bytes(), run_cfg.bm, run_cfg.bn);
    let (mi, ni, ki) = (m as i32, n as i32, k as i32);
    let (no_bias, no_res) = (0i32, 0i32);
    let mut bld = stream.launch_builder(kfn);
    bld.arg(x).arg(w).arg(&mut *y).arg(&mi).arg(&ni).arg(&ki)
        .arg(w).arg(&no_bias).arg(w).arg(&no_res);
    unsafe {
        bld.launch(launch)
            .map_err(|e| SynaptixError::Cuda(format!("launch best_gemm_bf16: {e:?}")))?;
    }
    Ok(())
}

pub fn best_gemm_bf16(
    kernels: &BestGemmBf16Kernels,
    stream: &Arc<CudaStream>,
    x: &CudaSlice<bf16>,
    w: &CudaSlice<bf16>,
    y: &mut CudaSlice<bf16>,
    m: u32,
    n: u32,
    k: u32,
) -> Result<()> {
    best_gemm_bf16_cfg(kernels, stream, x, w, y, m, n, k, Bf16Config::S3)
}

pub fn fits(m: u32, n: u32, k: u32) -> bool {
    m % BM == 0 && n % BN == 0 && k % (BK * WARP_TILE_K) == 0
}

#[allow(clippy::too_many_arguments)]
pub fn best_gemm_bf16_linear_u8(
    kernels: &BestGemmBf16Kernels,
    stream: &Arc<CudaStream>,
    w: &CudaSlice<u8>,
    x: &CudaSlice<u8>,
    out: &mut CudaSlice<u8>,
    n: u32,
    k: u32,
    m: u32,
    bias: Option<&CudaSlice<u8>>,
    residual: Option<&CudaSlice<u8>>,
) -> Result<()> {
    let env = Bf16Config::from_override();
    let part_cfg = env
        .filter(|c| kernels.fnref_part_cfg(*c).is_some())
        .unwrap_or_else(|| pick_part_cfg(m, n, k));
    let part = kernels
        .fnref_part_cfg(part_cfg)
        .ok_or_else(|| SynaptixError::Cuda("bf16 linear_u8: нет part-ядра".into()))?;
    let splitk = kernels
        .splitk
        .as_ref()
        .zip(kernels.splitk_reduce.as_ref())
        .map(|(a, b)| (a, b, kernels.splitk_cfg, kernels.splitk_align))
        .filter(|_| env.is_none());
    let swz_cfg = env.unwrap_or_else(|| pick_swz_cfg(m, n, k));
    let cfg = kernels
        .fnref(swz_cfg)
        .ok_or_else(|| SynaptixError::Cuda("bf16 linear_u8: нет ядра".into()))?;
    let k128 = pick_ksub(m)
        .and_then(|sub| pick_kvariant(kernels, sub, false, m))
        .filter(|_| env.is_none());
    if env.is_none() {
        let sb = splitk_b256_splits(m, n, k);
        if sb > 1 {
            if let (Some(skfn), Some(redfn)) =
                (kernels.splitk_b256.as_ref(), kernels.splitk_reduce.as_ref())
            {
                return launch_splitk_b256(
                    skfn, redfn, "gemm_bf16", stream, w, x, out, n, k, m, sb, bias, residual,
                );
            }
        }
        if tma_base_ok(n, k, bias, residual) && tma_zone(m) {

            let tma = if m <= 64 {
                kernels.tma_s5.as_ref().map(|f| (f, 5u32, 128u32, 64u32, 64u32))
            } else if big_tile_zone(m, n) {

                kernels.tma_b64x128_s3d.as_ref().map(|f| (f, 3u32, 256u32, 64u32, 128u32))
            } else if (129..=256).contains(&m) {

                kernels.tma_s5d.as_ref().map(|f| (f, 5u32, 256u32, 64u32, 64u32))
            } else {
                kernels.tma_s3.as_ref().map(|f| (f, 3u32, 128u32, 64u32, 64u32))
            };
            if let Some((tfn, stages, threads, bm, bn)) = tma {
                return launch_tma_64(kernels, tfn, stages, threads, bm, bn, "gemm_bf16", stream, w, x, out, n, k, m);
            }
        }
    }
    launch_tn_u8(part, part_cfg, cfg, swz_cfg, splitk, k128, "gemm_bf16", stream, w, x, out, n, k, m, bias, residual)
}

#[allow(clippy::too_many_arguments)]
pub fn best_gemm_f16tn_linear_u8(
    kernels: &BestGemmBf16Kernels,
    stream: &Arc<CudaStream>,
    w: &CudaSlice<u8>,
    x: &CudaSlice<u8>,
    out: &mut CudaSlice<u8>,
    n: u32,
    k: u32,
    m: u32,
    bias: Option<&CudaSlice<u8>>,
    residual: Option<&CudaSlice<u8>>,
) -> Result<()> {
    let env = Bf16Config::from_override();
    let part_cfg = env
        .filter(|c| kernels.fnref_f16_part_cfg(*c).is_some())
        .unwrap_or_else(|| pick_part_cfg(m, n, k));
    let part = kernels
        .fnref_f16_part_cfg(part_cfg)
        .ok_or_else(|| SynaptixError::Cuda("f16tn linear_u8: нет part-ядра".into()))?;
    let splitk = kernels
        .f16_splitk
        .as_ref()
        .zip(kernels.f16_splitk_reduce.as_ref())
        .map(|(a, b)| (a, b, kernels.splitk_cfg, kernels.splitk_align))
        .filter(|_| env.is_none());
    let swz_cfg = env.unwrap_or_else(|| pick_swz_cfg(m, n, k));
    let cfg = kernels
        .fnref_f16(swz_cfg)
        .ok_or_else(|| SynaptixError::Cuda("f16tn linear_u8: нет ядра".into()))?;
    let k128 = pick_ksub(m)
        .and_then(|sub| pick_kvariant(kernels, sub, true, m))
        .filter(|_| env.is_none());
    if env.is_none() {
        let sb = splitk_b256_splits(m, n, k);
        if sb > 1 {
            if let (Some(skfn), Some(redfn)) =
                (kernels.f16_splitk_b256.as_ref(), kernels.f16_splitk_reduce.as_ref())
            {
                return launch_splitk_b256(
                    skfn, redfn, "gemm_f16tn", stream, w, x, out, n, k, m, sb, bias, residual,
                );
            }
        }
        if tma_base_ok(n, k, bias, residual) && tma_zone(m) {

            let tma = if m <= 64 {
                kernels.f16_tma_s5.as_ref().map(|f| (f, 5u32, 128u32, 64u32, 64u32))
            } else if big_tile_zone(m, n) {
                kernels.f16_tma_b64x128_s3d.as_ref().map(|f| (f, 3u32, 256u32, 64u32, 128u32))
            } else if (129..=256).contains(&m) {
                kernels.f16_tma_s5d.as_ref().map(|f| (f, 5u32, 256u32, 64u32, 64u32))
            } else {
                kernels.f16_tma_s3.as_ref().map(|f| (f, 3u32, 128u32, 64u32, 64u32))
            };
            if let Some((tfn, stages, threads, bm, bn)) = tma {
                return launch_tma_64(kernels, tfn, stages, threads, bm, bn, "gemm_f16tn", stream, w, x, out, n, k, m);
            }
        }
    }
    launch_tn_u8(part, part_cfg, cfg, swz_cfg, splitk, k128, "gemm_f16tn", stream, w, x, out, n, k, m, bias, residual)
}

fn use_b256(m: u32, n: u32, _k: u32) -> bool {
    m >= 4000 || (n >= 16384 && m >= 2048)
}

fn use_s64(m: u32) -> bool {
    m <= 192
}

fn pick_ksub(m: u32) -> Option<u32> {
    if !use_s64(m) {
        None
    } else if m <= 64 {
        Some(4)
    } else {
        Some(2)
    }
}

#[allow(clippy::type_complexity)]
fn pick_kvariant<'a>(
    kernels: &'a BestGemmBf16Kernels,
    sub: u32,
    f16: bool,
    m: u32,
) -> Option<(&'a CudaFunction, u32, u32, u32, u32, u32)> {

    if m <= 32 {
        let f = if f16 { kernels.f16_k128m32l2.as_ref() } else { kernels.k128m32l2.as_ref() };
        f.map(|f| (f, 4, 128, 32, 32, 2 * 4 * (32 + 32) * BK * 2 * 2))
    } else {
        let f = match (sub, f16) {
            (4, false) => kernels.k128.as_ref(),
            (_, false) => kernels.k64.as_ref(),
            (4, true) => kernels.f16_k128.as_ref(),
            _ => kernels.f16_k64.as_ref(),
        };
        f.map(|f| (f, sub, 256, 64, 64, 2 * sub * (64 + 64) * BK * 2 * 2))
    }
}

fn pick_part_cfg(m: u32, n: u32, k: u32) -> Bf16Config {
    if use_s64(m) {
        Bf16Config::S64S6
    } else if use_b256(m, n, k) {

        Bf16Config::B256TS3
    } else {
        Bf16Config::S3
    }
}

fn pick_swz_cfg(m: u32, n: u32, k: u32) -> Bf16Config {
    if use_s64(m) {
        Bf16Config::S64S6
    } else if use_b256(m, n, k) {
        Bf16Config::B256TS3
    } else if m % BM == 0 && n % BN == 0 {
        if k >= 16384 {
            Bf16Config::S6
        } else if k >= 160 {
            Bf16Config::S5
        } else {
            Bf16Config::S4
        }
    } else {
        Bf16Config::S3
    }
}

fn big_tile_zone(m: u32, n: u32) -> bool {
    ((97..=128).contains(&m) || (193..=256).contains(&m)) && n < 16384 && n % 128 == 0
}

fn tma_zone(m: u32) -> bool {
    (33..=512).contains(&m)
}

fn tma_base_ok(
    n: u32,
    k: u32,
    bias: Option<&CudaSlice<u8>>,
    residual: Option<&CudaSlice<u8>>,
) -> bool {
    k % 64 == 0 && n % 64 == 0 && bias.is_none() && residual.is_none()
}

#[allow(clippy::too_many_arguments)]
fn launch_tma_64(
    kernels: &BestGemmBf16Kernels,
    kfn: &CudaFunction,
    stages: u32,
    threads: u32,
    bm: u32,
    bn: u32,
    tag: &str,
    stream: &Arc<CudaStream>,
    w: &CudaSlice<u8>,
    x: &CudaSlice<u8>,
    out: &mut CudaSlice<u8>,
    n: u32,
    k: u32,
    m: u32,
) -> Result<()> {
    use crate::runtime::tma::make_tma_desc_2d_u8_swz_l2;
    use cudarc::driver::sys::{CUtensorMapL2promotion, CUtensorMapSwizzle};
    use cudarc::driver::DevicePtr;
    let (x_ptr, _rx) = x.device_ptr(stream);
    let (w_ptr, _rw) = w.device_ptr(stream);
    let swz = CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B;
    let desc_for = |ptr: u64, rows: u32, box_r: u32| -> Result<Arc<crate::runtime::tma::TmaDesc>> {
        let key = (ptr, rows, k * 2 + box_r);
        let mut g = kernels.tma_descs.lock();
        if let Some(d) = g.get(&key) {
            return Ok(d.clone());
        }

        let l2 = CUtensorMapL2promotion::CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
        let d = Arc::new(make_tma_desc_2d_u8_swz_l2(stream, ptr, rows, k * 2, box_r, 128, swz, l2)?);
        if g.len() >= 512 {
            g.clear();
        }
        g.insert(key, d.clone());
        Ok(d)
    };
    let a_desc = desc_for(x_ptr, m, bm)?;
    let b_desc = desc_for(w_ptr, n, bn)?;
    let mn = (m as usize) * (n as usize);
    let mut out_s = out.slice_mut(..mn * 2);
    let mut y_v = unsafe { out_s.transmute_mut::<bf16>(mn) }
        .ok_or_else(|| SynaptixError::Cuda(format!("{tag} tma: transmute out")))?;
    let tiles_n = n / bn;
    let tiles_m = m.div_ceil(bm);
    let mut gr: u32 = if (n as u64) * (k as u64) * 2 <= 24 * 1024 * 1024 { 32 } else { 8 };
    while gr > 1 && tiles_n % gr != 0 {
        gr /= 2;
    }
    let gr = gr.max(1);
    let smem = stages * (bm + bn) * 128 + 2 * stages * 8;
    let mut bld = stream.launch_builder(kfn);
    bld.arg(&*a_desc)
        .arg(&*b_desc)
        .arg(&mut y_v)
        .arg(&m)
        .arg(&n)
        .arg(&k)
        .arg(&gr);
    unsafe {
        bld.launch(LaunchConfig {
            grid_dim: (tiles_n * tiles_m, 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: smem,
        })
        .map_err(|e| SynaptixError::Cuda(format!("launch {tag} tma: {e:?}")))?;
    }
    Ok(())
}

fn splitk_b256_splits(m: u32, n: u32, k: u32) -> u32 {
    if !(193..=256).contains(&m) || n % 128 != 0 || n >= 16384 || k < 8192 || k % 32 != 0 {
        return 1;
    }
    let tiles = (n / 128) * m.div_ceil(256);

    let splits = (164u32 / tiles.max(1)).clamp(2, 8);
    if splits <= 1 || tiles >= 164 {
        return 1;
    }
    splits
}

#[allow(clippy::too_many_arguments)]
fn launch_splitk_b256(
    skfn: &CudaFunction,
    redfn: &CudaFunction,
    tag: &str,
    stream: &Arc<CudaStream>,
    w: &CudaSlice<u8>,
    x: &CudaSlice<u8>,
    out: &mut CudaSlice<u8>,
    n: u32,
    k: u32,
    m: u32,
    splits: u32,
    bias: Option<&CudaSlice<u8>>,
    residual: Option<&CudaSlice<u8>>,
) -> Result<()> {
    let (nk, mk) = ((n * k) as usize, (m * k) as usize);
    let mn = (m as usize) * (n as usize);
    let w_v = unsafe { w.slice(..nk * 2).transmute::<bf16>(nk) }
        .ok_or_else(|| SynaptixError::Cuda(format!("{tag} splitk_b256: transmute w")))?;
    let x_v = unsafe { x.slice(..mk * 2).transmute::<bf16>(mk) }
        .ok_or_else(|| SynaptixError::Cuda(format!("{tag} splitk_b256: transmute x")))?;
    let mut out_s = out.slice_mut(..mn * 2);
    let mut y_v = unsafe { out_s.transmute_mut::<bf16>(mn) }
        .ok_or_else(|| SynaptixError::Cuda(format!("{tag} splitk_b256: transmute out")))?;
    let bias_v = match bias {
        Some(bb) => unsafe { bb.slice(..n as usize * 2).transmute::<bf16>(n as usize) }
            .ok_or_else(|| SynaptixError::Cuda(format!("{tag} splitk_b256: transmute bias")))?,
        None => unsafe { w.slice(..n as usize * 2).transmute::<bf16>(n as usize) }.unwrap(),
    };
    let resid_v = match residual {
        Some(rr) => unsafe { rr.slice(..mn * 2).transmute::<bf16>(mn) }
            .ok_or_else(|| SynaptixError::Cuda(format!("{tag} splitk_b256: transmute residual")))?,
        None => unsafe { w.slice(..mn.min(nk) * 2).transmute::<bf16>(mn.min(nk)) }.unwrap(),
    };
    let (has_bias_i, has_res_i): (i32, i32) =
        (if bias.is_some() { 1 } else { 0 }, if residual.is_some() { 1 } else { 0 });
    let chunk = k.div_ceil(splits).next_multiple_of(32);
    let used = k.div_ceil(chunk);

    let mut ws: CudaSlice<f32> = unsafe { stream.alloc(mn * used as usize) }
        .map_err(|e| SynaptixError::Cuda(format!("{tag} splitk_b256 ws: {e:?}")))?;
    let launch = LaunchConfig {
        grid_dim: (n / 128, m.div_ceil(256), used),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: Bf16Config::B256S3.smem_bytes(),
    };
    let (mi, ni, ki, chunk_i) = (m as i32, n as i32, k as i32, chunk as i32);
    let mut bld = stream.launch_builder(skfn);
    bld.arg(&x_v).arg(&w_v).arg(&mut ws).arg(&mi).arg(&ni).arg(&ki).arg(&chunk_i);
    unsafe {
        bld.launch(launch)
            .map_err(|e| SynaptixError::Cuda(format!("launch {tag} splitk_b256: {e:?}")))?;
    }
    let (mn_ll, splits_i) = (mn as i64, used as i32);
    let red_launch = LaunchConfig {
        grid_dim: ((mn as u32).div_ceil(THREADS).min(4096), 1, 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut bld = stream.launch_builder(redfn);
    bld.arg(&ws)
        .arg(&mut y_v)
        .arg(&mn_ll)
        .arg(&ni)
        .arg(&splits_i)
        .arg(&bias_v)
        .arg(&has_bias_i)
        .arg(&resid_v)
        .arg(&has_res_i);
    unsafe {
        bld.launch(red_launch)
            .map_err(|e| SynaptixError::Cuda(format!("launch {tag} splitk_b256-reduce: {e:?}")))?;
    }
    Ok(())
}

fn pick_splitk(m: u32, n: u32, k: u32, stages: u32, align: u32) -> (u32, u32) {
    if k % align != 0 {
        return (1, k);
    }
    if !use_s64(m) || k >= 8192 {

        return (1, k);
    }
    let blocks = n.div_ceil(Bf16Config::S64S3.bn) * m.div_ceil(Bf16Config::S64S3.bm);
    if blocks >= 128 {
        return (1, k);
    }
    let min_chunk = (stages * BK * WARP_TILE_K).max(align);
    let mut splits = 164u32.div_ceil(blocks).clamp(2, 8);
    loop {
        let chunk = k.div_ceil(splits).next_multiple_of(align);
        let used = k.div_ceil(chunk);
        let last = k - (used - 1) * chunk;
        if (last >= min_chunk && chunk >= min_chunk) || splits <= 2 {
            if used < 2 || last < min_chunk || chunk < min_chunk {
                return (1, k);
            }
            return (used, chunk);
        }
        splits -= 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_tn_u8(
    part_fn: &CudaFunction,
    part_cfg: Bf16Config,
    cfg_fn: &CudaFunction,
    swz_cfg: Bf16Config,
    splitk_fns: Option<(&CudaFunction, &CudaFunction, Bf16Config, u32)>,
    k128_fn: Option<(&CudaFunction, u32, u32, u32, u32, u32)>,
    tag: &str,
    stream: &Arc<CudaStream>,
    w: &CudaSlice<u8>,
    x: &CudaSlice<u8>,
    out: &mut CudaSlice<u8>,
    n: u32,
    k: u32,
    m: u32,
    bias: Option<&CudaSlice<u8>>,
    residual: Option<&CudaSlice<u8>>,
) -> Result<()> {
    if m == 0 || n == 0 {
        return Ok(());
    }

    let partial = m % swz_cfg.bm != 0 || n % swz_cfg.bn != 0;
    let run_cfg = if partial { part_cfg } else { swz_cfg };
    let k_step = BK * WARP_TILE_K;
    let num_k_tiles = (k + k_step - 1) / k_step;
    let (x_pad_hold, w_pad_hold, k) = if k % k_step == 0 && num_k_tiles >= run_cfg.stages {
        (None, None, k)
    } else {
        let k_pad = ((k + k_step - 1) / k_step).max(run_cfg.stages) * k_step;
        let mut xp = stream
            .ws_alloc_zeros::<u8>((m as usize) * (k_pad as usize) * 2)
            .map_err(|e| SynaptixError::Cuda(format!("{tag} K-pad alloc x: {e:?}")))?;
        let mut wp = stream
            .ws_alloc_zeros::<u8>((n as usize) * (k_pad as usize) * 2)
            .map_err(|e| SynaptixError::Cuda(format!("{tag} K-pad alloc w: {e:?}")))?;
        pad_copy_k_bytes(stream, x, &mut xp, m, k, k_pad)?;
        pad_copy_k_bytes(stream, w, &mut wp, n, k, k_pad)?;
        (Some(xp), Some(wp), k_pad)
    };
    let x = x_pad_hold.as_ref().unwrap_or(x);
    let w = w_pad_hold.as_ref().unwrap_or(w);
    let kfn = if partial { part_fn } else { cfg_fn };

    let (nk, mk, mn) = ((n * k) as usize, (m * k) as usize, (m * n) as usize);
    let w_v = unsafe { w.slice(..nk * 2).transmute::<bf16>(nk) }
        .ok_or_else(|| SynaptixError::Cuda(format!("{tag} linear_u8: transmute w")))?;
    let x_v = unsafe { x.slice(..mk * 2).transmute::<bf16>(mk) }
        .ok_or_else(|| SynaptixError::Cuda(format!("{tag} linear_u8: transmute x")))?;
    let mut out_s = out.slice_mut(..mn * 2);
    let mut y_v = unsafe { out_s.transmute_mut::<bf16>(mn) }
        .ok_or_else(|| SynaptixError::Cuda(format!("{tag} linear_u8: transmute out")))?;
    let bias_v = match bias {
        Some(bb) => unsafe { bb.slice(..n as usize * 2).transmute::<bf16>(n as usize) }
            .ok_or_else(|| SynaptixError::Cuda(format!("{tag} linear_u8: transmute bias")))?,
        None => unsafe { w.slice(..n as usize * 2).transmute::<bf16>(n as usize) }.unwrap(),
    };
    let resid_v = match residual {
        Some(rr) => unsafe { rr.slice(..mn * 2).transmute::<bf16>(mn) }
            .ok_or_else(|| SynaptixError::Cuda(format!("{tag} linear_u8: transmute residual")))?,
        None => unsafe { w.slice(..mn.min(nk) * 2).transmute::<bf16>(mn.min(nk)) }.unwrap(),
    };
    let has_bias_i: i32 = if bias.is_some() { 1 } else { 0 };
    let has_res_i: i32 = if residual.is_some() { 1 } else { 0 };
    if let Some((kfn128, sub, threads, bm, bn, smem)) = k128_fn {
        if use_s64(m) && k % (sub * 32) == 0 {
            let mut launch = launch_for(m, n, true, smem, bm, bn);
            launch.block_dim = (threads, 1, 1);
            let (mi, ni, ki) = (m as i32, n as i32, k as i32);
            let mut bld = stream.launch_builder(kfn128);
            bld.arg(&x_v)
                .arg(&w_v)
                .arg(&mut y_v)
                .arg(&mi)
                .arg(&ni)
                .arg(&ki)
                .arg(&bias_v)
                .arg(&has_bias_i)
                .arg(&resid_v)
                .arg(&has_res_i);
            unsafe {
                bld.launch(launch)
                    .map_err(|e| SynaptixError::Cuda(format!("launch {tag} k128: {e:?}")))?;
            }
            return Ok(());
        }
    }
    if let Some((skfn, redfn, sk_cfg, sk_align)) = splitk_fns {
        let (splits, chunk) = pick_splitk(m, n, k, sk_cfg.stages, sk_align);
        if splits > 1 {
            let s64 = sk_cfg;
            let mn = (m as usize) * (n as usize);

            let mut ws: CudaSlice<f32> = unsafe { stream.alloc(mn * splits as usize) }
                .map_err(|e| SynaptixError::Cuda(format!("{tag} splitk ws: {e:?}")))?;
            let launch = LaunchConfig {
                grid_dim: (n.div_ceil(s64.bn), m.div_ceil(s64.bm), splits),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: s64.smem_bytes(),
            };
            let (mi, ni, ki, chunk_i) = (m as i32, n as i32, k as i32, chunk as i32);
            let mut bld = stream.launch_builder(skfn);
            bld.arg(&x_v)
                .arg(&w_v)
                .arg(&mut ws)
                .arg(&mi)
                .arg(&ni)
                .arg(&ki)
                .arg(&chunk_i);
            unsafe {
                bld.launch(launch)
                    .map_err(|e| SynaptixError::Cuda(format!("launch {tag} splitk: {e:?}")))?;
            }
            let (mn_ll, splits_i) = (mn as i64, splits as i32);
            let red_launch = LaunchConfig {
                grid_dim: ((mn as u32).div_ceil(THREADS).min(4096), 1, 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut bld = stream.launch_builder(redfn);
            bld.arg(&ws)
                .arg(&mut y_v)
                .arg(&mn_ll)
                .arg(&ni)
                .arg(&splits_i)
                .arg(&bias_v)
                .arg(&has_bias_i)
                .arg(&resid_v)
                .arg(&has_res_i);
            unsafe {
                bld.launch(red_launch)
                    .map_err(|e| SynaptixError::Cuda(format!("launch {tag} splitk-reduce: {e:?}")))?;
            }
            return Ok(());
        }
    }
    let smem = run_cfg.smem_bytes();
    let launch = launch_for(m, n, partial, smem, run_cfg.bm, run_cfg.bn);
    let (mi, ni, ki) = (m as i32, n as i32, k as i32);
    let mut bld = stream.launch_builder(kfn);
    bld.arg(&x_v)
        .arg(&w_v)
        .arg(&mut y_v)
        .arg(&mi)
        .arg(&ni)
        .arg(&ki)
        .arg(&bias_v)
        .arg(&has_bias_i)
        .arg(&resid_v)
        .arg(&has_res_i);
    unsafe {
        bld.launch(launch)
            .map_err(|e| SynaptixError::Cuda(format!("launch {tag} linear_u8: {e:?}")))?;
    }
    Ok(())
}

pub(crate) fn copy_2d_bytes(
    stream: &Arc<CudaStream>,
    src: &CudaSlice<u8>,
    dst: &mut CudaSlice<u8>,
    rows: u32,
    width_bytes: usize,
    src_pitch_bytes: usize,
    dst_pitch_bytes: usize,
    dst_x_bytes: usize,
) -> Result<()> {
    use cudarc::driver::{sys, DevicePtr, DevicePtrMut};
    let src_p: sys::CUdeviceptr = {
        let (p, _g) = src.device_ptr(stream);
        p
    };
    let dst_p: sys::CUdeviceptr = {
        let (p, _g) = dst.device_ptr_mut(stream);
        p
    };
    let copy = sys::CUDA_MEMCPY2D_st {
        srcXInBytes: 0,
        srcY: 0,
        srcMemoryType: sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
        srcHost: std::ptr::null(),
        srcDevice: src_p,
        srcArray: std::ptr::null_mut(),
        srcPitch: src_pitch_bytes,
        dstXInBytes: dst_x_bytes,
        dstY: 0,
        dstMemoryType: sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
        dstHost: std::ptr::null_mut(),
        dstDevice: dst_p,
        dstArray: std::ptr::null_mut(),
        dstPitch: dst_pitch_bytes,
        WidthInBytes: width_bytes,
        Height: rows as usize,
    };
    unsafe {
        sys::cuMemcpy2DAsync_v2(&copy, stream.cu_stream())
            .result()
            .map_err(|e| SynaptixError::Cuda(format!("copy_2d cuMemcpy2D: {e:?}")))?;
    }
    Ok(())
}

pub(crate) fn pad_copy_k_bytes(
    stream: &Arc<CudaStream>,
    src: &CudaSlice<u8>,
    dst: &mut CudaSlice<u8>,
    rows: u32,
    k: u32,
    k_pad: u32,
) -> Result<()> {
    let row_bytes = (k as usize) * 2;
    copy_2d_bytes(stream, src, dst, rows, row_bytes, row_bytes, (k_pad as usize) * 2, 0)
}
