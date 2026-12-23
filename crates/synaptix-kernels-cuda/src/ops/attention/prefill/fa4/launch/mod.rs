use std::sync::Arc;

use cudarc::driver::{
    CudaSlice, CudaStream, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg,
};
use half::{bf16, f16};
use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};


const BM: u32 = 64;
const BN: u32 = 32;
const THREADS: u32 = 128;

const HD512_SMEM_BYTES: u32 = (64 * 520 + 16 * 520 + 16 * 264) * 2;

use super::kernels::*;
pub fn flash_splitq_u8(
    kernels: &FlashSplitQKernels,
    stream: &Arc<CudaStream>,
    q: &CudaSlice<u8>,
    q_off: usize,
    k: &CudaSlice<u8>,
    k_off: usize,
    v: &CudaSlice<u8>,
    v_off: usize,
    out: &mut CudaSlice<u8>,
    out_off: usize,
    b: u32,
    nh: u32,
    nkv: u32,
    t_q: u32,
    t_kv: u32,
    d: u32,
    scale: f32,
    causal: bool,
    t_stride: u32,
    dtype: DType,
    bshd: bool,
) -> Result<()> {
    if b == 0 || nh == 0 || t_q == 0 || t_kv == 0 {
        return Ok(());
    }
    if nkv == 0 || nh % nkv != 0 {
        return Err(SynaptixError::Cuda(format!(
            "flash_splitq: NH={nh} must be a multiple of NKV={nkv}"
        )));
    }
    if d == 256 && t_q >= 64 && matches!(dtype, DType::BF16 | DType::F16) {
        let k256 = super::hd256::FlashHd256Kernels::for_context(&stream.context())?;
        let t_stride_eff = if t_stride > 0 { t_stride } else { t_kv } as i64;
        let (q_st3, kv_st3, o_st3) = if bshd {
            (
                [(t_q as i64) * (nh as i64) * 256, 256, (nh as i64) * 256],
                [(t_kv as i64) * (nkv as i64) * 256, 256, (nkv as i64) * 256],
                [(t_q as i64) * (nh as i64) * 256, 256, (nh as i64) * 256],
            )
        } else {
            (
                [(nh as i64) * (t_q as i64) * 256, (t_q as i64) * 256, 256],
                [(nkv as i64) * t_stride_eff * 256, t_stride_eff * 256, 256],
                [(nh as i64) * (t_q as i64) * 256, (t_q as i64) * 256, 256],
            )
        };
        let (qp, _rq) = q.device_ptr(stream);
        let (kp, _rk) = k.device_ptr(stream);
        let (vp, _rv) = v.device_ptr(stream);
        let (op, _ro) = out.device_ptr_mut(stream);
        return super::hd256::flash_hd256_strided(
            &k256,
            stream,
            dtype,
            qp + q_off as u64,
            kp + k_off as u64,
            vp + v_off as u64,
            op + out_off as u64,
            b,
            nh,
            nkv,
            t_q,
            t_kv,
            scale,
            causal,
            q_st3,
            kv_st3,
            o_st3,
        );
    }
    let use_v6 = d == 128 && t_q >= 1024;
    let k6;
    let func = if use_v6 {
        k6 = FlashSplitQ6Kernels::for_context(&stream.context())?;
        match (dtype, bshd) {
            (DType::F16, false) => &k6.f16_hd128,
            (DType::BF16, false) => &k6.bf16_hd128,
            (DType::F16, true) => &k6.f16_hd128_bshd,
            (DType::BF16, true) => &k6.bf16_hd128_bshd,
            _ => return Err(SynaptixError::Unsupported("flash_splitq_u8: dtype (F16/BF16)")),
        }
    } else {
        splitq_pick_func(kernels, dtype, d, bshd)?
    };
    let cfg = if use_v6 {
        LaunchConfig {
            grid_dim: (t_q.div_ceil(128), b * nh, 1),
            block_dim: (384, 1, 1),
            shared_mem_bytes: 6 * 64 * d * 2,
        }
    } else {
        splitq_cfg(b, nh, t_q, d)
    };
    let esz = (dtype.size_in_bits() / 8) as usize;
    let t_stride_eff = if t_stride > 0 { t_stride } else { t_kv } as usize;
    let q_n = (b as usize) * (nh as usize) * (t_q as usize) * (d as usize);
    let kv_n = (b as usize) * (nkv as usize) * t_stride_eff * (d as usize);
    let (b_i, nh_i, nkv_i, tq_i, tkv_i) =
        (b as i32, nh as i32, nkv as i32, t_q as i32, t_kv as i32);
    let causal_i: i32 = if causal { 1 } else { 0 };
    let ts_i: i32 = t_stride as i32;
    macro_rules! run {
        ($t:ty) => {{
            let q_v = unsafe {
                q.slice(q_off..q_off + q_n * esz)
                    .transmute::<$t>(q_n)
                    .ok_or_else(|| SynaptixError::Cuda("flash_splitq u8: transmute q".into()))?
            };
            let k_v = unsafe {
                k.slice(k_off..k_off + kv_n * esz)
                    .transmute::<$t>(kv_n)
                    .ok_or_else(|| SynaptixError::Cuda("flash_splitq u8: transmute k".into()))?
            };
            let v_v = unsafe {
                v.slice(v_off..v_off + kv_n * esz)
                    .transmute::<$t>(kv_n)
                    .ok_or_else(|| SynaptixError::Cuda("flash_splitq u8: transmute v".into()))?
            };
            let mut o_s = out.slice_mut(out_off..out_off + q_n * esz);
            let mut o_v = unsafe {
                o_s.transmute_mut::<$t>(q_n)
                    .ok_or_else(|| SynaptixError::Cuda("flash_splitq u8: transmute out".into()))?
            };
            let mut bld = stream.launch_builder(func);
            bld.arg(&q_v)
                .arg(&k_v)
                .arg(&v_v)
                .arg(&mut o_v)
                .arg(&scale)
                .arg(&b_i)
                .arg(&nh_i)
                .arg(&nkv_i)
                .arg(&tq_i)
                .arg(&tkv_i)
                .arg(&causal_i)
                .arg(&ts_i);
            unsafe {
                bld.launch(cfg)
                    .map_err(|e| SynaptixError::Cuda(format!("launch flash_splitq u8: {e:?}")))?;
            }
        }};
    }
    match dtype {
        DType::F16 => run!(f16),
        DType::BF16 => run!(bf16),
        _ => return Err(SynaptixError::Unsupported("flash_splitq_u8: dtype (F16/BF16)")),
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn flash_splitq_varlen_bshd_u8(
    kernels: &FlashSplitQKernels,
    stream: &Arc<CudaStream>,
    q: &CudaSlice<u8>,
    k: &CudaSlice<u8>,
    v: &CudaSlice<u8>,
    out: &mut CudaSlice<u8>,
    tile_meta: &CudaSlice<u8>,
    n_tok: usize,
    num_tiles: u32,
    nh: u32,
    nkv: u32,
    d: u32,
    scale: f32,
    dtype: DType,
) -> Result<()> {
    if n_tok == 0 || num_tiles == 0 || nh == 0 {
        return Ok(());
    }
    if nkv == 0 || nh % nkv != 0 {
        return Err(SynaptixError::Cuda(format!(
            "flash_splitq_varlen: NH={nh} must be a multiple of NKV={nkv}"
        )));
    }
    let func = match (dtype, d) {
        (DType::F16, 64) => &kernels.f16_hd64_varlen_bshd,
        (DType::BF16, 64) => &kernels.bf16_hd64_varlen_bshd,
        (DType::F16, 128) => &kernels.f16_hd128_varlen_bshd,
        (DType::BF16, 128) => &kernels.bf16_hd128_varlen_bshd,
        _ => {
            return Err(SynaptixError::Unsupported(
                "flash_splitq_varlen_bshd: requires F16/BF16 and HD in {64, 128}",
            ))
        }
    };
    let shared_bytes: u32 = 4 * BN * (d + 8) * 2;
    let cfg = LaunchConfig {
        grid_dim: (num_tiles, nh, 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: shared_bytes,
    };
    let esz = (dtype.size_in_bits() / 8) as usize;
    let q_n = n_tok * (nh as usize) * (d as usize);
    let kv_n = n_tok * (nkv as usize) * (d as usize);
    let meta_n = (num_tiles as usize) * 3;
    let (nt_i, nh_i, nkv_i) = (num_tiles as i32, nh as i32, nkv as i32);
    let meta_v = unsafe {
        tile_meta
            .slice(0..meta_n * 4)
            .transmute::<u32>(meta_n)
            .ok_or_else(|| SynaptixError::Cuda("flash_splitq_varlen: transmute meta".into()))?
    };
    macro_rules! run {
        ($t:ty) => {{
            let q_v = unsafe {
                q.slice(0..q_n * esz)
                    .transmute::<$t>(q_n)
                    .ok_or_else(|| SynaptixError::Cuda("flash_splitq_varlen: transmute q".into()))?
            };
            let k_v = unsafe {
                k.slice(0..kv_n * esz)
                    .transmute::<$t>(kv_n)
                    .ok_or_else(|| SynaptixError::Cuda("flash_splitq_varlen: transmute k".into()))?
            };
            let v_v = unsafe {
                v.slice(0..kv_n * esz)
                    .transmute::<$t>(kv_n)
                    .ok_or_else(|| SynaptixError::Cuda("flash_splitq_varlen: transmute v".into()))?
            };
            let mut o_s = out.slice_mut(0..q_n * esz);
            let mut o_v = unsafe {
                o_s.transmute_mut::<$t>(q_n)
                    .ok_or_else(|| SynaptixError::Cuda("flash_splitq_varlen: transmute out".into()))?
            };
            let mut bld = stream.launch_builder(func);
            bld.arg(&q_v)
                .arg(&k_v)
                .arg(&v_v)
                .arg(&mut o_v)
                .arg(&meta_v)
                .arg(&scale)
                .arg(&nt_i)
                .arg(&nh_i)
                .arg(&nkv_i);
            unsafe {
                bld.launch(cfg)
                    .map_err(|e| SynaptixError::Cuda(format!("launch flash_splitq_varlen: {e:?}")))?;
            }
        }};
    }
    match dtype {
        DType::F16 => run!(f16),
        DType::BF16 => run!(bf16),
        _ => return Err(SynaptixError::Unsupported("flash_splitq_varlen: dtype (F16/BF16)")),
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn flash_splitq_window_u8(
    kernels: &FlashSplitQKernels,
    stream: &Arc<CudaStream>,
    dtype: DType,
    q: &CudaSlice<u8>,
    q_off: usize,
    k: &CudaSlice<u8>,
    k_off: usize,
    v: &CudaSlice<u8>,
    v_off: usize,
    out: &mut CudaSlice<u8>,
    out_off: usize,
    b: u32,
    nh: u32,
    nkv: u32,
    t_q: u32,
    t_kv: u32,
    scale: f32,
    causal: bool,
    t_stride: u32,
    window: i32,
) -> Result<()> {
    if b == 0 || nh == 0 || t_q == 0 || t_kv == 0 {
        return Ok(());
    }
    if nkv == 0 || nh % nkv != 0 {
        return Err(SynaptixError::Cuda(format!(
            "flash_splitq_window: NH={nh} must be a multiple of NKV={nkv}"
        )));
    }
    let d: u32 = 128;
    let use_v5 = t_q >= 1024;
    let func = match (dtype, use_v5) {
        (DType::BF16, true) => &kernels.bf16_hd128_v5_win,
        (DType::BF16, false) => &kernels.bf16_hd128_win,
        (DType::F16, true) => &kernels.f16_hd128_v5_win,
        (DType::F16, false) => &kernels.f16_hd128_win,
        _ => return Err(SynaptixError::Unsupported("flash_splitq_window: dtype (F16/BF16)")),
    };
    let cfg = if use_v5 {
        LaunchConfig {
            grid_dim: (t_q.div_ceil(BM), b * nh, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 2 * 64 * (d + 8) * 2,
        }
    } else {
        splitq_cfg(b, nh, t_q, d)
    };
    let esz = 2usize;
    let t_stride_eff = if t_stride > 0 { t_stride } else { t_kv } as usize;
    let q_n = (b as usize) * (nh as usize) * (t_q as usize) * (d as usize);
    let kv_n = ((b as usize - 1) * (nkv as usize) + (nkv as usize - 1)) * t_stride_eff * (d as usize)
        + (t_kv as usize) * (d as usize);
    let (b_i, nh_i, nkv_i, tq_i, tkv_i) =
        (b as i32, nh as i32, nkv as i32, t_q as i32, t_kv as i32);
    let causal_i: i32 = if causal { 1 } else { 0 };
    let ts_i: i32 = t_stride as i32;
    let q_v = unsafe {
        q.slice(q_off..q_off + q_n * esz)
            .transmute::<bf16>(q_n)
            .ok_or_else(|| SynaptixError::Cuda("flash_splitq_window: transmute q".into()))?
    };
    let k_v = unsafe {
        k.slice(k_off..k_off + kv_n * esz)
            .transmute::<bf16>(kv_n)
            .ok_or_else(|| SynaptixError::Cuda("flash_splitq_window: transmute k".into()))?
    };
    let v_v = unsafe {
        v.slice(v_off..v_off + kv_n * esz)
            .transmute::<bf16>(kv_n)
            .ok_or_else(|| SynaptixError::Cuda("flash_splitq_window: transmute v".into()))?
    };
    let mut o_s = out.slice_mut(out_off..out_off + q_n * esz);
    let mut o_v = unsafe {
        o_s.transmute_mut::<bf16>(q_n)
            .ok_or_else(|| SynaptixError::Cuda("flash_splitq_window: transmute out".into()))?
    };
    let mut bld = stream.launch_builder(func);
    bld.arg(&q_v)
        .arg(&k_v)
        .arg(&v_v)
        .arg(&mut o_v)
        .arg(&scale)
        .arg(&b_i)
        .arg(&nh_i)
        .arg(&nkv_i)
        .arg(&tq_i)
        .arg(&tkv_i)
        .arg(&causal_i)
        .arg(&ts_i)
        .arg(&window);
    unsafe {
        bld.launch(cfg)
            .map_err(|e| SynaptixError::Cuda(format!("launch flash_splitq_window: {e:?}")))?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn flash_splitq_window_u8_dev(
    kernels: &FlashSplitQKernels,
    stream: &Arc<CudaStream>,
    dtype: DType,
    q: &CudaSlice<u8>,
    q_off: usize,
    k: &CudaSlice<u8>,
    k_off: usize,
    v: &CudaSlice<u8>,
    v_off: usize,
    out: &mut CudaSlice<u8>,
    out_off: usize,
    tcache: &CudaSlice<u8>,
    tc_off: usize,
    b: u32,
    nh: u32,
    nkv: u32,
    t_q: u32,
    scale: f32,
    causal: bool,
    t_stride: u32,
    window: i32,
    d: u32,
) -> Result<()> {
    if b == 0 || nh == 0 || t_q == 0 {
        return Ok(());
    }
    if nkv == 0 || nh % nkv != 0 {
        return Err(SynaptixError::Cuda(format!(
            "flash_splitq_window_dev: NH={nh} must be a multiple of NKV={nkv}"
        )));
    }
    if t_stride == 0 {
        return Err(SynaptixError::Cuda(
            "flash_splitq_window_dev: t_stride must be > 0".into(),
        ));
    }
    let func = match (dtype, d) {
        (DType::BF16, 128) => &kernels.bf16_hd128_win_dev,
        (DType::F16, 128) => &kernels.f16_hd128_win_dev,
        (DType::BF16, 256) => &kernels.bf16_hd256_win_dev,
        (DType::F16, 256) => &kernels.f16_hd256_win_dev,
        (DType::BF16 | DType::F16, _) => {
            return Err(SynaptixError::Unsupported("flash_splitq_window_dev: HD (128/256)"))
        }
        _ => return Err(SynaptixError::Unsupported("flash_splitq_window_dev: dtype (F16/BF16)")),
    };
    let cfg = splitq_cfg(b, nh, t_q, d);
    let esz = 2usize;
    let t_stride_eff = t_stride as usize;
    let q_n = (b as usize) * (nh as usize) * (t_q as usize) * (d as usize);
    let kv_n = ((b as usize - 1) * (nkv as usize) + (nkv as usize - 1)) * t_stride_eff * (d as usize)
        + t_stride_eff * (d as usize);
    let (b_i, nh_i, nkv_i, tq_i) = (b as i32, nh as i32, nkv as i32, t_q as i32);
    let causal_i: i32 = if causal { 1 } else { 0 };
    let ts_i: i32 = t_stride as i32;
    let tc_view = unsafe {
        tcache
            .slice(tc_off..tc_off + 4)
            .transmute::<i32>(1)
            .ok_or_else(|| SynaptixError::Cuda("flash_splitq_window_dev: transmute tcache".into()))?
    };
    let q_v = unsafe {
        q.slice(q_off..q_off + q_n * esz)
            .transmute::<bf16>(q_n)
            .ok_or_else(|| SynaptixError::Cuda("flash_splitq_window_dev: transmute q".into()))?
    };
    let k_v = unsafe {
        k.slice(k_off..k_off + kv_n * esz)
            .transmute::<bf16>(kv_n)
            .ok_or_else(|| SynaptixError::Cuda("flash_splitq_window_dev: transmute k".into()))?
    };
    let v_v = unsafe {
        v.slice(v_off..v_off + kv_n * esz)
            .transmute::<bf16>(kv_n)
            .ok_or_else(|| SynaptixError::Cuda("flash_splitq_window_dev: transmute v".into()))?
    };
    let mut o_s = out.slice_mut(out_off..out_off + q_n * esz);
    let mut o_v = unsafe {
        o_s.transmute_mut::<bf16>(q_n)
            .ok_or_else(|| SynaptixError::Cuda("flash_splitq_window_dev: transmute out".into()))?
    };
    let mut bld = stream.launch_builder(func);
    bld.arg(&q_v)
        .arg(&k_v)
        .arg(&v_v)
        .arg(&mut o_v)
        .arg(&scale)
        .arg(&b_i)
        .arg(&nh_i)
        .arg(&nkv_i)
        .arg(&tq_i)
        .arg(&tc_view)
        .arg(&causal_i)
        .arg(&ts_i)
        .arg(&window);
    unsafe {
        bld.launch(cfg)
            .map_err(|e| SynaptixError::Cuda(format!("launch flash_splitq_window_dev: {e:?}")))?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn flash_splitq_hd512_u8(
    kernels: &FlashSplitQKernels,
    stream: &Arc<CudaStream>,
    dtype: DType,
    q: &CudaSlice<u8>,
    q_off: usize,
    k: &CudaSlice<u8>,
    k_off: usize,
    v: &CudaSlice<u8>,
    v_off: usize,
    out: &mut CudaSlice<u8>,
    out_off: usize,
    tkv: Hd512Tkv<'_>,
    b: u32,
    nh: u32,
    nkv: u32,
    t_q: u32,
    scale: f32,
    causal: bool,
    t_stride: u32,
) -> Result<()> {
    const D: usize = 512;
    if b == 0 || nh == 0 || t_q == 0 {
        return Ok(());
    }
    if nkv == 0 || nh % nkv != 0 {
        return Err(SynaptixError::Cuda(format!(
            "flash_splitq_hd512: NH={nh} must be a multiple of NKV={nkv}"
        )));
    }
    let t_stride_eff = match (&tkv, t_stride) {
        (Hd512Tkv::Host(t), 0) => *t as usize,
        (Hd512Tkv::Device(..), 0) => {
            return Err(SynaptixError::Cuda(
                "flash_splitq_hd512_dev: t_stride must be > 0".into(),
            ))
        }
        (_, ts) => ts as usize,
    };
    let func = match (dtype, &tkv) {
        (DType::F16, Hd512Tkv::Host(_)) => &kernels.f16_hd512,
        (DType::BF16, Hd512Tkv::Host(_)) => &kernels.bf16_hd512,
        (DType::F16, Hd512Tkv::Device(..)) => &kernels.f16_hd512_dev,
        (DType::BF16, Hd512Tkv::Device(..)) => &kernels.bf16_hd512_dev,
        _ => return Err(SynaptixError::Unsupported("flash_splitq_hd512: dtype (F16/BF16)")),
    };
    let cfg = LaunchConfig {
        grid_dim: (t_q.div_ceil(BM), b * nh, 2),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: HD512_SMEM_BYTES,
    };
    let esz = 2usize;
    let q_n = (b as usize) * (nh as usize) * (t_q as usize) * D;
    let kv_n = (b as usize) * (nkv as usize) * t_stride_eff * D;
    let (b_i, nh_i, nkv_i, tq_i) = (b as i32, nh as i32, nkv as i32, t_q as i32);
    let causal_i: i32 = if causal { 1 } else { 0 };
    let ts_i: i32 = t_stride as i32;
    let q_v = unsafe {
        q.slice(q_off..q_off + q_n * esz)
            .transmute::<bf16>(q_n)
            .ok_or_else(|| SynaptixError::Cuda("flash_splitq_hd512: transmute q".into()))?
    };
    let k_v = unsafe {
        k.slice(k_off..k_off + kv_n * esz)
            .transmute::<bf16>(kv_n)
            .ok_or_else(|| SynaptixError::Cuda("flash_splitq_hd512: transmute k".into()))?
    };
    let v_v = unsafe {
        v.slice(v_off..v_off + kv_n * esz)
            .transmute::<bf16>(kv_n)
            .ok_or_else(|| SynaptixError::Cuda("flash_splitq_hd512: transmute v".into()))?
    };
    let mut o_s = out.slice_mut(out_off..out_off + q_n * esz);
    let mut o_v = unsafe {
        o_s.transmute_mut::<bf16>(q_n)
            .ok_or_else(|| SynaptixError::Cuda("flash_splitq_hd512: transmute out".into()))?
    };
    let mut bld = stream.launch_builder(func);
    bld.arg(&q_v).arg(&k_v).arg(&v_v).arg(&mut o_v).arg(&scale).arg(&b_i).arg(&nh_i).arg(&nkv_i).arg(&tq_i);
    match tkv {
        Hd512Tkv::Host(t) => {
            let t_i = t as i32;
            bld.arg(&t_i).arg(&causal_i).arg(&ts_i);
            unsafe {
                bld.launch(cfg)
                    .map_err(|e| SynaptixError::Cuda(format!("launch flash_splitq_hd512: {e:?}")))?;
            }
        }
        Hd512Tkv::Device(tcache, tc_off) => {
            let tc_view = unsafe {
                tcache
                    .slice(tc_off..tc_off + 4)
                    .transmute::<i32>(1)
                    .ok_or_else(|| SynaptixError::Cuda("flash_splitq_hd512_dev: transmute tcache".into()))?
            };
            bld.arg(&tc_view).arg(&causal_i).arg(&ts_i);
            unsafe {
                bld.launch(cfg)
                    .map_err(|e| SynaptixError::Cuda(format!("launch flash_splitq_hd512_dev: {e:?}")))?;
            }
        }
    }
    Ok(())
}

pub enum Hd512Tkv<'a> {
    Host(u32),

    Device(&'a CudaSlice<u8>, usize),
}

pub fn flash_splitq_u8_dev(
    kernels: &FlashSplitQKernels,
    stream: &Arc<CudaStream>,
    q: &CudaSlice<u8>,
    q_off: usize,
    k: &CudaSlice<u8>,
    k_off: usize,
    v: &CudaSlice<u8>,
    v_off: usize,
    out: &mut CudaSlice<u8>,
    out_off: usize,
    tcache: &CudaSlice<u8>,
    tc_off: usize,
    b: u32,
    nh: u32,
    nkv: u32,
    t_q: u32,
    d: u32,
    scale: f32,
    causal: bool,
    t_stride: u32,
    dtype: DType,
) -> Result<()> {
    if b == 0 || nh == 0 || t_q == 0 {
        return Ok(());
    }
    if nkv == 0 || nh % nkv != 0 {
        return Err(SynaptixError::Cuda(format!(
            "flash_splitq_dev: NH={nh} must be a multiple of NKV={nkv}"
        )));
    }
    if t_stride == 0 {
        return Err(SynaptixError::Cuda(
            "flash_splitq_dev: t_stride must be > 0 (device-resident-Tkv requires preallocated KV view)".into(),
        ));
    }
    let func = splitq_pick_func_dev(kernels, dtype, d)?;
    let cfg = splitq_cfg(b, nh, t_q, d);
    let esz = (dtype.size_in_bits() / 8) as usize;
    let t_stride_eff = t_stride as usize;
    let q_n = (b as usize) * (nh as usize) * (t_q as usize) * (d as usize);
    let kv_n = (b as usize) * (nkv as usize) * t_stride_eff * (d as usize);
    let (b_i, nh_i, nkv_i, tq_i) = (b as i32, nh as i32, nkv as i32, t_q as i32);
    let causal_i: i32 = if causal { 1 } else { 0 };
    let ts_i: i32 = t_stride as i32;
    let tc_view = unsafe {
        tcache
            .slice(tc_off..tc_off + 4)
            .transmute::<i32>(1)
            .ok_or_else(|| SynaptixError::Cuda("flash_splitq_dev: transmute tcache".into()))?
    };
    macro_rules! run {
        ($t:ty) => {{
            let q_v = unsafe {
                q.slice(q_off..q_off + q_n * esz)
                    .transmute::<$t>(q_n)
                    .ok_or_else(|| SynaptixError::Cuda("flash_splitq_dev: transmute q".into()))?
            };
            let k_v = unsafe {
                k.slice(k_off..k_off + kv_n * esz)
                    .transmute::<$t>(kv_n)
                    .ok_or_else(|| SynaptixError::Cuda("flash_splitq_dev: transmute k".into()))?
            };
            let v_v = unsafe {
                v.slice(v_off..v_off + kv_n * esz)
                    .transmute::<$t>(kv_n)
                    .ok_or_else(|| SynaptixError::Cuda("flash_splitq_dev: transmute v".into()))?
            };
            let mut o_s = out.slice_mut(out_off..out_off + q_n * esz);
            let mut o_v = unsafe {
                o_s.transmute_mut::<$t>(q_n)
                    .ok_or_else(|| SynaptixError::Cuda("flash_splitq_dev: transmute out".into()))?
            };
            let mut bld = stream.launch_builder(func);
            bld.arg(&q_v)
                .arg(&k_v)
                .arg(&v_v)
                .arg(&mut o_v)
                .arg(&scale)
                .arg(&b_i)
                .arg(&nh_i)
                .arg(&nkv_i)
                .arg(&tq_i)
                .arg(&tc_view)
                .arg(&causal_i)
                .arg(&ts_i);
            unsafe {
                bld.launch(cfg)
                    .map_err(|e| SynaptixError::Cuda(format!("launch flash_splitq_dev: {e:?}")))?;
            }
        }};
    }
    match dtype {
        DType::F16 => run!(f16),
        DType::BF16 => run!(bf16),
        _ => {
            return Err(SynaptixError::Unsupported(
                "flash_splitq_u8_dev: dtype (F16/BF16)",
            ))
        }
    }
    Ok(())
}
