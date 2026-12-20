use std::sync::{Arc, OnceLock};

use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg};
use parking_lot::Mutex;
use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};

use crate::runtime::compile::{compile_module_with_opts, load_fn};

pub struct DitRmsKernels {
    _module: Arc<CudaModule>,
    rwsq_bf16: CudaFunction,
    rwsq_f16: CudaFunction,
    rgrq_bf16: CudaFunction,
    rgrq_f16: CudaFunction,
    qkv_bf16: CudaFunction,
    qkv_f16: CudaFunction,
}

static CACHE: OnceLock<Mutex<Vec<(usize, Arc<DitRmsKernels>)>>> = OnceLock::new();

impl DitRmsKernels {
    pub fn for_context(ctx: &Arc<CudaContext>) -> Result<Arc<Self>> {
        let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
        let key = Arc::as_ptr(ctx) as usize;
        if let Some((_, v)) = cache.lock().iter().find(|(k, _)| *k == key) {
            return Ok(v.clone());
        }
        let src = include_str!("dit_rms.cu");
        let module = compile_module_with_opts(ctx, src, "dit_rms.cu", &[], None)?;
        let new = Arc::new(Self {
            rwsq_bf16: load_fn(&module, "rms_w_scale_quant_mxfp8_bf16")?,
            rwsq_f16: load_fn(&module, "rms_w_scale_quant_mxfp8_f16")?,
            rgrq_bf16: load_fn(&module, "rms_gate_res_rms_mod_quant_mxfp8_bf16")?,
            rgrq_f16: load_fn(&module, "rms_gate_res_rms_mod_quant_mxfp8_f16")?,
            qkv_bf16: load_fn(&module, "qkv_qk_norm_rope_inplace_bf16")?,
            qkv_f16: load_fn(&module, "qkv_qk_norm_rope_inplace_f16")?,
            _module: module,
        });
        cache.lock().push((key, new.clone()));
        Ok(new)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn rms_w_scale_quant_mxfp8(
    k: &DitRmsKernels,
    stream: &Arc<CudaStream>,
    (x, x_off): (&CudaSlice<u8>, usize),
    (w, w_off): (&CudaSlice<u8>, usize),
    (scale, scale_off): (&CudaSlice<u8>, usize),
    packed: &mut CudaSlice<u8>,
    scales: &mut CudaSlice<u8>,
    m: usize,
    d: usize,
    eps: f32,
    dtype: DType,
) -> Result<()> {
    if d == 0 || d % 32 != 0 || x_off % 16 != 0 {
        return Err(SynaptixError::Unsupported("rms_w_scale_quant_mxfp8: D%32 or align"));
    }
    if m == 0 {
        return Ok(());
    }
    let fun = match dtype {
        DType::BF16 => &k.rwsq_bf16,
        DType::F16 => &k.rwsq_f16,
        _ => return Err(SynaptixError::Unsupported("rms_w_scale_quant_mxfp8: dtype")),
    };
    let (xp, _gx) = x.device_ptr(stream);
    let (wp, _gw) = w.device_ptr(stream);
    let (sp, _gs) = scale.device_ptr(stream);
    let (pp, _gp) = packed.device_ptr_mut(stream);
    let (scp, _gsc) = scales.device_ptr_mut(stream);
    let (x_ptr, w_ptr, s_ptr) = (xp + x_off as u64, wp + w_off as u64, sp + scale_off as u64);
    let (mi, di) = (m as i32, d as i32);
    let threads: u32 = if d >= 2048 { 512 } else { 256 };
    let cfg = LaunchConfig {
        grid_dim: (m as u32, 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut b = stream.launch_builder(fun);
    b.arg(&x_ptr).arg(&w_ptr).arg(&s_ptr).arg(&pp).arg(&scp).arg(&mi).arg(&di).arg(&eps);
    unsafe { b.launch(cfg) }
        .map_err(|e| SynaptixError::Cuda(format!("launch rms_w_scale_quant_mxfp8: {e:?}")))?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn rms_gate_res_rms_mod_quant_mxfp8(
    k: &DitRmsKernels,
    stream: &Arc<CudaStream>,
    (x, x_off): (&CudaSlice<u8>, usize),
    (o, o_off): (&CudaSlice<u8>, usize),
    (w_o, w_o_off): (&CudaSlice<u8>, usize),
    (gate_raw, gate_off): (&CudaSlice<u8>, usize),
    x_out: &mut CudaSlice<u8>,
    next: Option<(
        (&CudaSlice<u8>, usize),
        (&CudaSlice<u8>, usize),
        &mut CudaSlice<u8>,
        &mut CudaSlice<u8>,
    )>,
    m: usize,
    d: usize,
    eps: f32,
    dtype: DType,
) -> Result<()> {
    if d == 0 || d % 32 != 0 || x_off % 16 != 0 || o_off % 16 != 0 || w_o_off % 16 != 0 || gate_off % 16 != 0 {
        return Err(SynaptixError::Unsupported("rms_gate_res_rms_mod_quant_mxfp8: D%32 or align"));
    }
    if m == 0 {
        return Ok(());
    }
    let fun = match dtype {
        DType::BF16 => &k.rgrq_bf16,
        DType::F16 => &k.rgrq_f16,
        _ => return Err(SynaptixError::Unsupported("rms_gate_res_rms_mod_quant_mxfp8: dtype")),
    };
    let (xp, _gx) = x.device_ptr(stream);
    let (op, _go) = o.device_ptr(stream);
    let (wop, _gwo) = w_o.device_ptr(stream);
    let (gp, _gg) = gate_raw.device_ptr(stream);
    let (xop, _gxo) = x_out.device_ptr_mut(stream);
    let (x_ptr, o_ptr, wo_ptr, g_ptr) = (
        xp + x_off as u64,
        op + o_off as u64,
        wop + w_o_off as u64,
        gp + gate_off as u64,
    );
    let (mi, di) = (m as i32, d as i32);
    let threads: u32 = if d >= 2048 { 512 } else { 256 };
    let cfg = LaunchConfig {
        grid_dim: (m as u32, 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    };
    if let Some(((wn, wn_off), (sn, sn_off), packed, scales)) = next {
        let (wnp, _gwn) = wn.device_ptr(stream);
        let (snp, _gsn) = sn.device_ptr(stream);
        let (pp, _gp) = packed.device_ptr_mut(stream);
        let (scp, _gsc) = scales.device_ptr_mut(stream);
        let (wn_ptr, sn_ptr) = (wnp + wn_off as u64, snp + sn_off as u64);
        let mut b = stream.launch_builder(fun);
        b.arg(&x_ptr)
            .arg(&o_ptr)
            .arg(&wo_ptr)
            .arg(&g_ptr)
            .arg(&xop)
            .arg(&wn_ptr)
            .arg(&sn_ptr)
            .arg(&pp)
            .arg(&scp)
            .arg(&mi)
            .arg(&di)
            .arg(&eps);
        unsafe { b.launch(cfg) }
            .map_err(|e| SynaptixError::Cuda(format!("launch rms_gate_res_rms_mod_quant_mxfp8: {e:?}")))?;
    } else {
        let null_ptr: u64 = 0;
        let mut b = stream.launch_builder(fun);
        b.arg(&x_ptr)
            .arg(&o_ptr)
            .arg(&wo_ptr)
            .arg(&g_ptr)
            .arg(&xop)
            .arg(&null_ptr)
            .arg(&null_ptr)
            .arg(&null_ptr)
            .arg(&null_ptr)
            .arg(&mi)
            .arg(&di)
            .arg(&eps);
        unsafe { b.launch(cfg) }
            .map_err(|e| SynaptixError::Cuda(format!("launch rms_gate_res_rms_mod_quant_mxfp8: {e:?}")))?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn qkv_qk_norm_rope_inplace(
    k: &DitRmsKernels,
    stream: &Arc<CudaStream>,
    (qkv, qkv_off): (&mut CudaSlice<u8>, usize),
    (norm_q, nq_off): (&CudaSlice<u8>, usize),
    (norm_k, nk_off): (&CudaSlice<u8>, usize),
    (cos, cos_off): (&CudaSlice<u8>, usize),
    (sin, sin_off): (&CudaSlice<u8>, usize),
    s: usize,
    h: usize,
    d: usize,
    eps: f32,
    dtype: DType,
) -> Result<()> {
    if d == 0 || d % 64 != 0 || d > 512 {
        return Err(SynaptixError::Unsupported("qkv_qk_norm_rope_inplace: D%64 != 0 or D > 512"));
    }
    if s == 0 || h == 0 {
        return Ok(());
    }
    let fun = match dtype {
        DType::BF16 => &k.qkv_bf16,
        DType::F16 => &k.qkv_f16,
        _ => return Err(SynaptixError::Unsupported("qkv_qk_norm_rope_inplace: dtype")),
    };
    let (qp, _gq) = qkv.device_ptr_mut(stream);
    let (nqp, _gnq) = norm_q.device_ptr(stream);
    let (nkp, _gnk) = norm_k.device_ptr(stream);
    let (cp, _gc) = cos.device_ptr(stream);
    let (sp, _gs) = sin.device_ptr(stream);
    let qkv_ptr = qp + qkv_off as u64;
    let nq_ptr = nqp + nq_off as u64;
    let nk_ptr = nkp + nk_off as u64;
    let c_ptr = cp + cos_off as u64;
    let s_ptr = sp + sin_off as u64;
    let (si, hi, di) = (s as i32, h as i32, d as i32);
    let total_warps = 2 * s * h;
    let cfg = LaunchConfig {
        grid_dim: (total_warps.div_ceil(8) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut b = stream.launch_builder(fun);
    b.arg(&qkv_ptr)
        .arg(&nq_ptr)
        .arg(&nk_ptr)
        .arg(&c_ptr)
        .arg(&s_ptr)
        .arg(&si)
        .arg(&hi)
        .arg(&di)
        .arg(&eps);
    unsafe { b.launch(cfg) }
        .map_err(|e| SynaptixError::Cuda(format!("launch qkv_qk_norm_rope_inplace: {e:?}")))?;
    Ok(())
}
