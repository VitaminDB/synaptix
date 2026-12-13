use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use half::{bf16, f16};
use synaptix_core::error::{Result, SynaptixError};

use crate::ops::attention::linear::raw::LinearAttnRawKernels;
use crate::ops::conv::d1::causal::CausalConv1dKernels;
use crate::ops::attention::linear::gated_delta_rule::GatedDeltaRuleKernels;
use crate::runtime::wsalloc::WsAlloc;

const CONV_BLOCK: u32 = 128;

fn tm<T>() -> usize {
    std::mem::size_of::<T>()
}

#[allow(clippy::too_many_arguments)]
pub fn linear_attn_decode_step_u8_dev(
    conv_kernels: &CausalConv1dKernels,
    prep_kernels: &LinearAttnRawKernels,
    gdr_kernels: &GatedDeltaRuleKernels,
    stream: &Arc<CudaStream>,
    qkv: (&CudaSlice<u8>, usize),
    conv_w: (&CudaSlice<u8>, usize),
    a: (&CudaSlice<u8>, usize),
    b_in: (&CudaSlice<u8>, usize),
    dt_bias: (&CudaSlice<u8>, usize),
    a_log: (&CudaSlice<u8>, usize),
    z: (&CudaSlice<u8>, usize),
    norm_w: (&CudaSlice<u8>, usize),
    conv_state: &mut CudaSlice<u8>,
    conv_state_off: usize,
    ssm_state: &mut CudaSlice<u8>,
    ssm_state_off: usize,
    out: &mut CudaSlice<u8>,
    out_off: usize,
    num_k: u32,
    num_v: u32,
    dk: u32,
    dv: u32,
    conv_kernel: u32,
    q_scale: f32,
    eps: f32,
    gate_sigmoid: bool,
    is_bf16: bool,
) -> Result<()> {
    if num_k == 0 || num_v % num_k != 0 {
        return Err(SynaptixError::Cuda(format!(
            "linear_decode: num_v {num_v} must be multiple of num_k {num_k}"
        )));
    }
    let (nv, hk, hv) = (num_v as usize, dk as usize, dv as usize);
    let key_dim = num_k as usize * hk;
    let value_dim = nv * hv;
    let conv_dim = key_dim * 2 + value_dim;
    let conv_w_len = conv_dim * conv_kernel as usize;
    let state_rows = (conv_kernel as usize).saturating_sub(1);
    let n_rep = num_v / num_k;

    let cerr = |what: &str| SynaptixError::Cuda(format!("linear_decode transmute {what}"));
    let lerr = |what: &str, e: cudarc::driver::DriverError| {
        SynaptixError::Cuda(format!("launch {what}: {e:?}"))
    };
    let aerr = |what: &str, e: cudarc::driver::DriverError| {
        SynaptixError::Cuda(format!("linear_decode alloc {what}: {e:?}"))
    };

    let fused_ok = true;

    let ks_n = {
        let mut k = 1usize;
        while k < 8 && 2 * k * (n_rep as usize) * hv <= 1024 && hk % (2 * k) == 0 {
            k *= 2;
        }
        k
    };
    if fused_ok && hk == hv && hk.is_power_of_two() && (n_rep as usize) * hk * ks_n <= 1024 {
        let dt_v = unsafe {
            dt_bias
                .0
                .slice(dt_bias.1..dt_bias.1 + nv * tm::<f32>())
                .transmute::<f32>(nv)
                .ok_or_else(|| cerr("dt_bias"))?
        };
        let al_v = unsafe {
            a_log
                .0
                .slice(a_log.1..a_log.1 + nv * tm::<f32>())
                .transmute::<f32>(nv)
                .ok_or_else(|| cerr("a_log"))?
        };
        let mut ss_s =
            ssm_state.slice_mut(ssm_state_off..ssm_state_off + nv * hk * hv * tm::<f32>());
        let mut ss_v = unsafe {
            ss_s.transmute_mut::<f32>(nv * hk * hv)
                .ok_or_else(|| cerr("ssm_state"))?
        };

        let x_v = qkv.0.slice(qkv.1..qkv.1 + conv_dim * 2);
        let w_v = conv_w.0.slice(conv_w.1..conv_w.1 + conv_w_len * 2);
        let a_v = a.0.slice(a.1..a.1 + nv * 2);
        let b_v = b_in.0.slice(b_in.1..b_in.1 + nv * 2);
        let gate_v = z.0.slice(z.1..z.1 + value_dim * 2);
        let nw_v = norm_w.0.slice(norm_w.1..norm_w.1 + hv * 2);
        let mut cs_v = conv_state.slice_mut(conv_state_off..conv_state_off + state_rows * conv_dim * 2);
        let mut out_v = out.slice_mut(out_off..out_off + value_dim * 2);
        if n_rep > 1 {
            let ks_v = {
                let want = 8usize;
                let mut k = 1usize;
                while 2 * k <= want && 2 * k * hv <= 1024 && hk % (2 * k) == 0 {
                    k *= 2;
                }
                k
            };
            let cs_bytes = state_rows * conv_dim * 2;
            let mut cs_in = unsafe { stream.ws_alloc::<u8>(cs_bytes.max(2)) }.map_err(|e| aerr("conv_in", e))?;
            stream
                .memcpy_dtod(&cs_v.slice(0..cs_bytes), &mut cs_in.slice_mut(0..cs_bytes))
                .map_err(|e| SynaptixError::Cuda(format!("linear_decode: копия conv_state: {e:?}")))?;
            let shared = ((2 * hk + (3 + ks_v) * hv + 2) * tm::<f32>()) as u32;
            let cfg = LaunchConfig { grid_dim: (num_v, 1, 1), block_dim: ((hv * ks_v) as u32, 1, 1), shared_mem_bytes: shared };
            let ks_u = ks_v as u32;
            let gate_mode: u32 = gate_sigmoid as u32;
            let func = if is_bf16 { gdr_kernels.decode_step_v_bf16_fn() } else { gdr_kernels.decode_step_v_fn() };
            let mut bld = stream.launch_builder(func);
            bld.arg(&x_v)
                .arg(&cs_in)
                .arg(&mut cs_v)
                .arg(&w_v)
                .arg(&a_v)
                .arg(&b_v)
                .arg(&dt_v)
                .arg(&al_v)
                .arg(&mut ss_v)
                .arg(&gate_v)
                .arg(&nw_v)
                .arg(&mut out_v)
                .arg(&q_scale)
                .arg(&eps)
                .arg(&num_k)
                .arg(&n_rep)
                .arg(&dk)
                .arg(&dv)
                .arg(&conv_kernel)
                .arg(&ks_u)
                .arg(&gate_mode);
            unsafe {
                bld.launch(cfg).map_err(|e| lerr("gdn_decode_step_v", e))?;
            }
            return Ok(());
        }
        let shared = ((2 * hk + (3 + ks_n) * n_rep as usize * hv + 2 * n_rep as usize) * tm::<f32>()) as u32;
        let cfg = LaunchConfig {
            grid_dim: (num_k, 1, 1),
            block_dim: (n_rep * dv * ks_n as u32, 1, 1),
            shared_mem_bytes: shared,
        };
        let ks_u = ks_n as u32;
        let gate_mode: u32 = gate_sigmoid as u32;
        let func = if is_bf16 { gdr_kernels.decode_step_bf16_fn() } else { gdr_kernels.decode_step_fn() };
        let mut bld = stream.launch_builder(func);
        bld.arg(&x_v)
            .arg(&mut cs_v)
            .arg(&w_v)
            .arg(&a_v)
            .arg(&b_v)
            .arg(&dt_v)
            .arg(&al_v)
            .arg(&mut ss_v)
            .arg(&gate_v)
            .arg(&nw_v)
            .arg(&mut out_v)
            .arg(&q_scale)
            .arg(&eps)
            .arg(&num_k)
            .arg(&n_rep)
            .arg(&dk)
            .arg(&dv)
            .arg(&conv_kernel)
            .arg(&ks_u)
            .arg(&gate_mode);
        unsafe {
            bld.launch(cfg).map_err(|e| lerr("gdn_decode_step", e))?;
        }
        return Ok(());
    }
    if is_bf16 {
        let _ = bf16::ZERO;
        return Err(SynaptixError::Unsupported("linear_attn_decode_step: BF16 поддержан только слитым ядром"));
    }

    let mut post_conv = stream
        .ws_alloc_zeros::<f16>(conv_dim)
        .map_err(|e| aerr("post_conv", e))?;
    let mut beta = stream.ws_alloc_zeros::<f32>(nv).map_err(|e| aerr("beta", e))?;
    let mut g = stream.ws_alloc_zeros::<f32>(nv).map_err(|e| aerr("g", e))?;
    let mut q = stream
        .ws_alloc_zeros::<f32>(nv * hk)
        .map_err(|e| aerr("q", e))?;
    let mut k = stream
        .ws_alloc_zeros::<f32>(nv * hk)
        .map_err(|e| aerr("k", e))?;
    let mut v = stream
        .ws_alloc_zeros::<f32>(nv * hv)
        .map_err(|e| aerr("v", e))?;

    {
        let x_v = unsafe {
            qkv.0
                .slice(qkv.1..qkv.1 + conv_dim * tm::<f16>())
                .transmute::<f16>(conv_dim)
                .ok_or_else(|| cerr("qkv"))?
        };
        let w_v = unsafe {
            conv_w
                .0
                .slice(conv_w.1..conv_w.1 + conv_w_len * tm::<f16>())
                .transmute::<f16>(conv_w_len)
                .ok_or_else(|| cerr("conv_w"))?
        };
        let mut cs_s = conv_state
            .slice_mut(conv_state_off..conv_state_off + state_rows * conv_dim * tm::<f16>());
        let mut cs_v = unsafe {
            cs_s.transmute_mut::<f16>(state_rows * conv_dim)
                .ok_or_else(|| cerr("conv_state"))?
        };
        let cfg = LaunchConfig {
            grid_dim: ((conv_dim as u32).div_ceil(CONV_BLOCK), 1, 1),
            block_dim: (CONV_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let (cd_i, k_i, silu_i) = (conv_dim as i32, conv_kernel as i32, 1i32);
        let mut bld = stream.launch_builder(conv_kernels.update_f16_fn());
        bld.arg(&x_v)
            .arg(&mut cs_v)
            .arg(&w_v)
            .arg(&mut post_conv)
            .arg(&cd_i)
            .arg(&k_i)
            .arg(&silu_i);
        unsafe {
            bld.launch(cfg)
                .map_err(|e| lerr("causal_conv1d_update", e))?;
        }
    }

    {
        let a_v = unsafe {
            a.0.slice(a.1..a.1 + nv * tm::<f16>())
                .transmute::<f16>(nv)
                .ok_or_else(|| cerr("a"))?
        };
        let b_v = unsafe {
            b_in.0
                .slice(b_in.1..b_in.1 + nv * tm::<f16>())
                .transmute::<f16>(nv)
                .ok_or_else(|| cerr("b"))?
        };
        let dt_v = unsafe {
            dt_bias
                .0
                .slice(dt_bias.1..dt_bias.1 + nv * tm::<f32>())
                .transmute::<f32>(nv)
                .ok_or_else(|| cerr("dt_bias"))?
        };
        let al_v = unsafe {
            a_log
                .0
                .slice(a_log.1..a_log.1 + nv * tm::<f32>())
                .transmute::<f32>(nv)
                .ok_or_else(|| cerr("a_log"))?
        };
        let block = hk.max(hv) as u32;
        let cfg = LaunchConfig {
            grid_dim: (num_v, 1, 4),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let key_dim_u = key_dim as u32;
        let mut bld = stream.launch_builder(prep_kernels.prep_fused_fn());
        bld.arg(&b_v)
            .arg(&a_v)
            .arg(&dt_v)
            .arg(&al_v)
            .arg(&mut beta)
            .arg(&mut g)
            .arg(&post_conv)
            .arg(&mut q)
            .arg(&mut k)
            .arg(&mut v)
            .arg(&num_v)
            .arg(&n_rep)
            .arg(&dk)
            .arg(&dv)
            .arg(&key_dim_u);
        unsafe {
            bld.launch(cfg)
                .map_err(|e| lerr("linear_attn_prep_fused", e))?;
        }
    }

    {
        let gate_v = unsafe {
            z.0.slice(z.1..z.1 + value_dim * tm::<f16>())
                .transmute::<f16>(value_dim)
                .ok_or_else(|| cerr("z"))?
        };
        let nw_v = unsafe {
            norm_w
                .0
                .slice(norm_w.1..norm_w.1 + hv * tm::<f16>())
                .transmute::<f16>(hv)
                .ok_or_else(|| cerr("norm_w"))?
        };
        let mut ss_s =
            ssm_state.slice_mut(ssm_state_off..ssm_state_off + nv * hk * hv * tm::<f32>());
        let mut ss_v = unsafe {
            ss_s.transmute_mut::<f32>(nv * hk * hv)
                .ok_or_else(|| cerr("ssm_state"))?
        };
        let mut out_s = out.slice_mut(out_off..out_off + value_dim * tm::<f16>());
        let mut out_v = unsafe {
            out_s
                .transmute_mut::<f16>(value_dim)
                .ok_or_else(|| cerr("out"))?
        };
        let shared = ((3 * dk + dv + 4) as usize * tm::<f32>()) as u32;
        let cfg = LaunchConfig {
            grid_dim: (1, num_v, 1),
            block_dim: (dk, 1, 1),
            shared_mem_bytes: shared,
        };
        let b_u = 1u32;
        let gate_mode: u32 = gate_sigmoid as u32;
        let mut bld = stream.launch_builder(gdr_kernels.step_fused_rms_fn());
        bld.arg(&q)
            .arg(&k)
            .arg(&v)
            .arg(&g)
            .arg(&beta)
            .arg(&mut ss_v)
            .arg(&gate_v)
            .arg(&nw_v)
            .arg(&mut out_v)
            .arg(&q_scale)
            .arg(&eps)
            .arg(&b_u)
            .arg(&num_v)
            .arg(&dk)
            .arg(&dv)
            .arg(&gate_mode);
        unsafe {
            bld.launch(cfg)
                .map_err(|e| lerr("gated_delta_rule_step_fused_rms_norm", e))?;
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn linear_attn_verify_steps_u8_dev(
    gdr_kernels: &GatedDeltaRuleKernels,
    stream: &Arc<CudaStream>,
    all_in: (&CudaSlice<u8>, usize),
    conv_w: (&CudaSlice<u8>, usize),
    dt_bias: (&CudaSlice<u8>, usize),
    a_log: (&CudaSlice<u8>, usize),
    norm_w: (&CudaSlice<u8>, usize),
    conv_state: &mut CudaSlice<u8>,
    conv_state_off: usize,
    ssm_state: &mut CudaSlice<u8>,
    ssm_state_off: usize,
    snap_conv: &mut CudaSlice<u8>,
    snap_conv_off: usize,
    snap_ssm: &mut CudaSlice<u8>,
    snap_ssm_off: usize,
    out: &mut CudaSlice<u8>,
    out_off: usize,
    s_steps: u32,
    num_k: u32,
    num_v: u32,
    dk: u32,
    dv: u32,
    conv_kernel: u32,
    q_scale: f32,
    eps: f32,
    gate_sigmoid: bool,
    is_bf16: bool,
) -> Result<()> {
    if num_k == 0 || num_v % num_k != 0 || dk != dv || dk > 128 || dv % 16 != 0 || s_steps == 0 {
        return Err(SynaptixError::Unsupported("linear_attn_verify_steps: shape"));
    }
    let (s, nk, nv, hk, hv) = (
        s_steps as usize,
        num_k as usize,
        num_v as usize,
        dk as usize,
        dv as usize,
    );
    let n_rep = num_v / num_k;
    let key_dim = nk * hk;
    let value_dim = nv * hv;
    let conv_dim = 2 * key_dim + value_dim;
    let all_stride = conv_dim + value_dim + 2 * nv;
    let km1 = (conv_kernel as usize).saturating_sub(1);
    let conv_w_len = conv_dim * conv_kernel as usize;

    let cerr = |what: &str| SynaptixError::Cuda(format!("linear_verify transmute {what}"));
    let aerr = |what: &str, e: cudarc::driver::DriverError| {
        SynaptixError::Cuda(format!("linear_verify alloc {what}: {e:?}"))
    };
    let lerr = |what: &str, e: cudarc::driver::DriverError| {
        SynaptixError::Cuda(format!("launch {what}: {e:?}"))
    };

    let all_v = all_in.0.slice(all_in.1..all_in.1 + s * all_stride * 2);
    let cw_v = conv_w.0.slice(conv_w.1..conv_w.1 + conv_w_len * 2);
    let nw_v = norm_w.0.slice(norm_w.1..norm_w.1 + hv * 2);
    let dt_v = unsafe {
        dt_bias
            .0
            .slice(dt_bias.1..dt_bias.1 + nv * tm::<f32>())
            .transmute::<f32>(nv)
            .ok_or_else(|| cerr("dt_bias"))?
    };
    let al_v = unsafe {
        a_log
            .0
            .slice(a_log.1..a_log.1 + nv * tm::<f32>())
            .transmute::<f32>(nv)
            .ok_or_else(|| cerr("a_log"))?
    };
    let mut cs_v = conv_state.slice_mut(conv_state_off..conv_state_off + km1 * conv_dim * 2);
    let snap_n = s.saturating_sub(1).max(1);
    let mut sc_v = snap_conv.slice_mut(snap_conv_off..snap_conv_off + snap_n * km1 * conv_dim * 2);
    let mut ss_s = ssm_state.slice_mut(ssm_state_off..ssm_state_off + nv * hk * hv * tm::<f32>());
    let mut ss_v = unsafe {
        ss_s.transmute_mut::<f32>(nv * hk * hv)
            .ok_or_else(|| cerr("ssm_state"))?
    };
    let mut snap_ss_s = snap_ssm.slice_mut(snap_ssm_off..snap_ssm_off + snap_n * nv * hk * hv * tm::<f32>());
    let mut snap_ss_v = unsafe {
        snap_ss_s
            .transmute_mut::<f32>(snap_n * nv * hk * hv)
            .ok_or_else(|| cerr("snap_ssm"))?
    };
    let mut out_v = out.slice_mut(out_off..out_off + s * value_dim * 2);

    let mut q_buf = unsafe { stream.ws_alloc::<f32>(s * nk * hk) }.map_err(|e| aerr("q", e))?;
    let mut k_buf = unsafe { stream.ws_alloc::<f32>(s * nk * hk) }.map_err(|e| aerr("k", e))?;
    let mut v_buf = unsafe { stream.ws_alloc::<f32>(s * nv * hv) }.map_err(|e| aerr("v", e))?;
    let mut g_buf = unsafe { stream.ws_alloc::<f32>(s * nv) }.map_err(|e| aerr("g", e))?;
    let mut b_buf = unsafe { stream.ws_alloc::<f32>(s * nv) }.map_err(|e| aerr("beta", e))?;
    let mut core_buf = unsafe { stream.ws_alloc::<f32>(s * nv * hv) }.map_err(|e| aerr("core", e))?;

    {
        let cfg = LaunchConfig {
            grid_dim: (num_k, 1, 1),
            block_dim: (dk, 1, 1),
            shared_mem_bytes: (hk * tm::<f32>()) as u32,
        };
        let mut bld = stream.launch_builder(gdr_kernels.verify_prep_fn(is_bf16));
        bld.arg(&all_v)
            .arg(&mut cs_v)
            .arg(&mut sc_v)
            .arg(&cw_v)
            .arg(&dt_v)
            .arg(&al_v)
            .arg(&mut q_buf)
            .arg(&mut k_buf)
            .arg(&mut v_buf)
            .arg(&mut g_buf)
            .arg(&mut b_buf)
            .arg(&q_scale)
            .arg(&s_steps)
            .arg(&num_k)
            .arg(&n_rep)
            .arg(&dk)
            .arg(&dv)
            .arg(&conv_kernel);
        unsafe {
            bld.launch(cfg).map_err(|e| lerr("gdn_verify_prep", e))?;
        }
    }

    {
        let cfg = LaunchConfig {
            grid_dim: (num_v, dv / 16, 1),
            block_dim: (16, 8, 1),
            shared_mem_bytes: 0,
        };
        let mut bld = stream.launch_builder(gdr_kernels.verify_scan_fn());
        bld.arg(&q_buf)
            .arg(&k_buf)
            .arg(&v_buf)
            .arg(&g_buf)
            .arg(&b_buf)
            .arg(&mut ss_v)
            .arg(&mut snap_ss_v)
            .arg(&mut core_buf)
            .arg(&s_steps)
            .arg(&num_k)
            .arg(&n_rep)
            .arg(&dk)
            .arg(&dv);
        unsafe {
            bld.launch(cfg).map_err(|e| lerr("gdn_verify_scan", e))?;
        }
    }

    {
        let cfg = LaunchConfig {
            grid_dim: (num_v, s_steps, 1),
            block_dim: (dv, 1, 1),
            shared_mem_bytes: (hv * tm::<f32>()) as u32,
        };
        let conv_dim_u = conv_dim as u32;
        let all_stride_u = all_stride as u32;
        let gate_mode = gate_sigmoid as u32;
        let mut bld = stream.launch_builder(gdr_kernels.verify_norm_fn(is_bf16));
        bld.arg(&core_buf)
            .arg(&all_v)
            .arg(&nw_v)
            .arg(&mut out_v)
            .arg(&eps)
            .arg(&s_steps)
            .arg(&num_v)
            .arg(&dv)
            .arg(&conv_dim_u)
            .arg(&all_stride_u)
            .arg(&gate_mode);
        unsafe {
            bld.launch(cfg).map_err(|e| lerr("gdn_verify_norm", e))?;
        }
    }

    Ok(())
}
