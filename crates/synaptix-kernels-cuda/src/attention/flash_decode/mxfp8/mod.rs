use std::sync::Arc;

use cudarc::driver::{
    CudaSlice, CudaStream, CudaView,
    LaunchConfig, PushKernelArg,
};
use half::{bf16, f16};
use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};

use crate::runtime::wsalloc::WsAlloc;

const BLOCK: u32 = 128;
const SPLIT_K_MAX: u32 = 32;

use super::dense::*;
#[allow(clippy::too_many_arguments)]
pub fn flash_decode_mxfp8_u8(
    kernels: &FlashDecodeKernels,
    stream: &Arc<CudaStream>,
    q: &CudaSlice<u8>,
    q_off: usize,
    k: &CudaSlice<u8>,
    k_off: usize,
    v: &CudaSlice<u8>,
    v_off: usize,
    k_scale: &CudaSlice<u8>,
    ks_off: usize,
    v_scale: &CudaSlice<u8>,
    vs_off: usize,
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
    split_k: u32,
    t_stride: u32,
    q_dtype: DType,
) -> Result<()> {
    if b == 0 || nh == 0 || t_q == 0 || t_kv == 0 || d == 0 {
        return Ok(());
    }
    if d % 32 != 0 {
        return Err(SynaptixError::Cuda(format!("flash mxfp8: d={d} must be %32")));
    }
    validate(nh, nkv, d, split_k)?;
    let esz_q = (q_dtype.size_in_bits() / 8) as usize;
    let t_stride_eff = if t_stride > 0 { t_stride } else { t_kv } as usize;
    let nb = (d / 32) as usize;
    let q_n = (b as usize) * (nh as usize) * (t_q as usize) * (d as usize);
    let kv_n = (b as usize) * (nkv as usize) * t_stride_eff * (d as usize);

    let scale_n = (b as usize) * (nkv as usize) * t_stride_eff * nb;
    let rows = b * nh * t_q;
    let n_partials = (rows as usize) * (split_k as usize);
    let mut partial_acc = stream
        .ws_alloc_zeros::<f32>(n_partials * d as usize)
        .map_err(|e| SynaptixError::Cuda(format!("alloc partial_acc: {e:?}")))?;
    let mut partial_m = stream
        .ws_alloc_zeros::<f32>(n_partials)
        .map_err(|e| SynaptixError::Cuda(format!("alloc partial_m: {e:?}")))?;
    let mut partial_l = stream
        .ws_alloc_zeros::<f32>(n_partials)
        .map_err(|e| SynaptixError::Cuda(format!("alloc partial_l: {e:?}")))?;
    let (b_i, nh_i, nkv_i, tq_i, tkv_i, d_i, sk_i) = (
        b as i32,
        nh as i32,
        nkv as i32,
        t_q as i32,
        t_kv as i32,
        d as i32,
        split_k as i32,
    );
    let causal_i: i32 = if causal { 1 } else { 0 };
    let ts_i: i32 = t_stride as i32;

    let smem = (2 * d + 128) * 4;
    let split_cfg = LaunchConfig {
        grid_dim: (rows, split_k, 1),
        block_dim: (BLOCK, 1, 1),
        shared_mem_bytes: smem,
    };
    let merge_cfg = LaunchConfig {
        grid_dim: (rows, 1, 1),
        block_dim: (BLOCK, 1, 1),
        shared_mem_bytes: 0,
    };
    let k_v = k.slice(k_off..k_off + kv_n);
    let v_v = v.slice(v_off..v_off + kv_n);
    let ks_v = k_scale.slice(ks_off..ks_off + scale_n);
    let vs_v = v_scale.slice(vs_off..vs_off + scale_n);

    macro_rules! run {
        ($t:ty, $split:expr, $merge:expr) => {{
            let q_v = unsafe {
                q.slice(q_off..q_off + q_n * esz_q)
                    .transmute::<$t>(q_n)
                    .ok_or_else(|| SynaptixError::Cuda("flash mxfp8: transmute q".into()))?
            };
            {
                let mut bld = stream.launch_builder($split);
                bld.arg(&q_v)
                    .arg(&k_v)
                    .arg(&v_v)
                    .arg(&ks_v)
                    .arg(&vs_v)
                    .arg(&mut partial_acc)
                    .arg(&mut partial_m)
                    .arg(&mut partial_l)
                    .arg(&b_i)
                    .arg(&nh_i)
                    .arg(&nkv_i)
                    .arg(&tq_i)
                    .arg(&tkv_i)
                    .arg(&d_i)
                    .arg(&scale)
                    .arg(&causal_i)
                    .arg(&sk_i)
                    .arg(&ts_i);
                unsafe {
                    bld.launch(split_cfg).map_err(|e| {
                        SynaptixError::Cuda(format!("launch flash mxfp8 split: {e:?}"))
                    })?;
                }
            }
            {
                let mut o_s = out.slice_mut(out_off..out_off + q_n * esz_q);
                let mut o_v = unsafe {
                    o_s.transmute_mut::<$t>(q_n)
                        .ok_or_else(|| SynaptixError::Cuda("flash mxfp8: transmute out".into()))?
                };
                let mut bld = stream.launch_builder($merge);
                bld.arg(&partial_acc)
                    .arg(&partial_m)
                    .arg(&partial_l)
                    .arg(&mut o_v)
                    .arg(&b_i)
                    .arg(&nh_i)
                    .arg(&tq_i)
                    .arg(&d_i)
                    .arg(&sk_i);
                unsafe {
                    bld.launch(merge_cfg).map_err(|e| {
                        SynaptixError::Cuda(format!("launch flash mxfp8 merge: {e:?}"))
                    })?;
                }
            }
        }};
    }

    match q_dtype {
        DType::F32 => run!(f32, &kernels.split_mxfp8_f32, &kernels.merge_f32),
        DType::F16 => run!(f16, &kernels.split_mxfp8_f16, &kernels.merge_f16),
        DType::BF16 => run!(bf16, &kernels.split_mxfp8_bf16, &kernels.merge_bf16),
        _ => return Err(SynaptixError::Unsupported("flash_decode_mxfp8_u8: q dtype")),
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn flash_decode_mxfp8_u8_dev(
    kernels: &FlashDecodeKernels,
    stream: &Arc<CudaStream>,
    q: &CudaSlice<u8>,
    q_off: usize,
    k: &CudaSlice<u8>,
    k_off: usize,
    v: &CudaSlice<u8>,
    v_off: usize,
    k_scale: &CudaSlice<u8>,
    ks_off: usize,
    v_scale: &CudaSlice<u8>,
    vs_off: usize,
    out: &mut CudaSlice<u8>,
    out_off: usize,
    b: u32,
    nh: u32,
    nkv: u32,
    t_q: u32,
    tkv_dev: &CudaView<u32>,
    d: u32,
    scale: f32,
    causal: bool,
    split_k: u32,
    t_stride: u32,
    q_dtype: DType,
) -> Result<()> {
    if b == 0 || nh == 0 || t_q == 0 || d == 0 {
        return Ok(());
    }
    if t_stride == 0 {
        return Err(SynaptixError::Cuda(
            "flash_decode_mxfp8_u8_dev: требуется preallocated буфер (t_stride > 0)".into(),
        ));
    }
    if d % 32 != 0 {
        return Err(SynaptixError::Cuda(format!("flash mxfp8 dev: d={d} must be %32")));
    }
    validate(nh, nkv, d, split_k)?;
    let esz_q = (q_dtype.size_in_bits() / 8) as usize;
    let t_stride_eff = t_stride as usize;
    let nb = (d / 32) as usize;
    let q_n = (b as usize) * (nh as usize) * (t_q as usize) * (d as usize);
    let kv_n = (b as usize) * (nkv as usize) * t_stride_eff * (d as usize);
    let scale_n = (b as usize) * (nkv as usize) * t_stride_eff * nb;
    let rows = b * nh * t_q;
    let n_partials = (rows as usize) * (split_k as usize);
    let mut partial_acc = stream
        .ws_alloc_zeros::<f32>(n_partials * d as usize)
        .map_err(|e| SynaptixError::Cuda(format!("alloc partial_acc: {e:?}")))?;
    let mut partial_m = stream
        .ws_alloc_zeros::<f32>(n_partials)
        .map_err(|e| SynaptixError::Cuda(format!("alloc partial_m: {e:?}")))?;
    let mut partial_l = stream
        .ws_alloc_zeros::<f32>(n_partials)
        .map_err(|e| SynaptixError::Cuda(format!("alloc partial_l: {e:?}")))?;
    let (b_i, nh_i, nkv_i, tq_i, d_i, sk_i) =
        (b as i32, nh as i32, nkv as i32, t_q as i32, d as i32, split_k as i32);
    let causal_i: i32 = if causal { 1 } else { 0 };
    let ts_i: i32 = t_stride as i32;
    let smem = (2 * d + 128) * 4;
    let split_cfg = LaunchConfig {
        grid_dim: (rows, split_k, 1),
        block_dim: (BLOCK, 1, 1),
        shared_mem_bytes: smem,
    };
    let merge_cfg = LaunchConfig {
        grid_dim: (rows, 1, 1),
        block_dim: (BLOCK, 1, 1),
        shared_mem_bytes: 0,
    };
    let k_v = k.slice(k_off..k_off + kv_n);
    let v_v = v.slice(v_off..v_off + kv_n);
    let ks_v = k_scale.slice(ks_off..ks_off + scale_n);
    let vs_v = v_scale.slice(vs_off..vs_off + scale_n);

    macro_rules! run {
        ($t:ty, $split:expr, $merge:expr) => {{
            let q_v = unsafe {
                q.slice(q_off..q_off + q_n * esz_q)
                    .transmute::<$t>(q_n)
                    .ok_or_else(|| SynaptixError::Cuda("flash mxfp8 dev: transmute q".into()))?
            };
            {
                let mut bld = stream.launch_builder($split);
                bld.arg(&q_v)
                    .arg(&k_v)
                    .arg(&v_v)
                    .arg(&ks_v)
                    .arg(&vs_v)
                    .arg(&mut partial_acc)
                    .arg(&mut partial_m)
                    .arg(&mut partial_l)
                    .arg(&b_i)
                    .arg(&nh_i)
                    .arg(&nkv_i)
                    .arg(&tq_i)
                    .arg(tkv_dev)
                    .arg(&d_i)
                    .arg(&scale)
                    .arg(&causal_i)
                    .arg(&sk_i)
                    .arg(&ts_i);
                unsafe {
                    bld.launch(split_cfg).map_err(|e| {
                        SynaptixError::Cuda(format!("launch flash mxfp8 dev split: {e:?}"))
                    })?;
                }
            }
            {
                let mut o_s = out.slice_mut(out_off..out_off + q_n * esz_q);
                let mut o_v = unsafe {
                    o_s.transmute_mut::<$t>(q_n)
                        .ok_or_else(|| SynaptixError::Cuda("flash mxfp8 dev: transmute out".into()))?
                };
                let mut bld = stream.launch_builder($merge);
                bld.arg(&partial_acc)
                    .arg(&partial_m)
                    .arg(&partial_l)
                    .arg(&mut o_v)
                    .arg(&b_i)
                    .arg(&nh_i)
                    .arg(&tq_i)
                    .arg(&d_i)
                    .arg(&sk_i);
                unsafe {
                    bld.launch(merge_cfg).map_err(|e| {
                        SynaptixError::Cuda(format!("launch flash mxfp8 dev merge: {e:?}"))
                    })?;
                }
            }
        }};
    }

    match q_dtype {
        DType::F32 => run!(f32, &kernels.split_mxfp8_f32_dev, &kernels.merge_f32),
        DType::F16 => run!(f16, &kernels.split_mxfp8_f16_dev, &kernels.merge_f16),
        DType::BF16 => run!(bf16, &kernels.split_mxfp8_bf16_dev, &kernels.merge_bf16),
        _ => return Err(SynaptixError::Unsupported("flash_decode_mxfp8_u8_dev: q dtype")),
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn flash_decode_f32(
    kernels: &FlashDecodeKernels,
    stream: &Arc<CudaStream>,
    q: &CudaSlice<f32>,
    k: &CudaSlice<f32>,
    v: &CudaSlice<f32>,
    out: &mut CudaSlice<f32>,
    b: u32,
    nh: u32,
    nkv: u32,
    t_q: u32,
    t_kv: u32,
    d: u32,
    scale: f32,
    causal: bool,
    split_k: u32,
) -> Result<()> {
    flash_decode::<f32>(
        kernels,
        stream,
        q,
        k,
        v,
        out,
        b,
        nh,
        nkv,
        t_q,
        t_kv,
        d,
        scale,
        causal,
        split_k,
        0,
        DType::F32,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn flash_decode_f16(
    kernels: &FlashDecodeKernels,
    stream: &Arc<CudaStream>,
    q: &CudaSlice<f16>,
    k: &CudaSlice<f16>,
    v: &CudaSlice<f16>,
    out: &mut CudaSlice<f16>,
    b: u32,
    nh: u32,
    nkv: u32,
    t_q: u32,
    t_kv: u32,
    d: u32,
    scale: f32,
    causal: bool,
    split_k: u32,
) -> Result<()> {
    flash_decode::<f16>(
        kernels,
        stream,
        q,
        k,
        v,
        out,
        b,
        nh,
        nkv,
        t_q,
        t_kv,
        d,
        scale,
        causal,
        split_k,
        0,
        DType::F16,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn flash_decode_bf16(
    kernels: &FlashDecodeKernels,
    stream: &Arc<CudaStream>,
    q: &CudaSlice<bf16>,
    k: &CudaSlice<bf16>,
    v: &CudaSlice<bf16>,
    out: &mut CudaSlice<bf16>,
    b: u32,
    nh: u32,
    nkv: u32,
    t_q: u32,
    t_kv: u32,
    d: u32,
    scale: f32,
    causal: bool,
    split_k: u32,
) -> Result<()> {
    flash_decode::<bf16>(
        kernels,
        stream,
        q,
        k,
        v,
        out,
        b,
        nh,
        nkv,
        t_q,
        t_kv,
        d,
        scale,
        causal,
        split_k,
        0,
        DType::BF16,
    )
}
