use std::sync::Arc;

use cudarc::driver::{
    CudaFunction, LaunchConfig, PushKernelArg,
};
use synaptix_core::backend::{BinaryOp, UnaryOp};
use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};
use synaptix_core::tensor::layout::Layout;
use synaptix_core::tensor::storage::{CudaBuf, Storage};


const MAX_RANK: usize = 8;
const BLOCK: u32 = 256;

use super::kernels::*;
#[allow(clippy::too_many_arguments)]
pub enum TernaryFusedKind {
    FmaFlat,
    FmaRowb,
    ModRowb,
    ModFlat,
}

pub fn run_ternary_fused(
    kernels: &ElementwiseKernels,
    kind: TernaryFusedKind,
    x: (&Storage, &Layout),
    b: (&Storage, &Layout),
    c: (&Storage, &Layout),
    dst: (&mut Storage, &Layout),
) -> Result<()> {
    let (x_st, x_lo) = x;
    let (b_st, b_lo) = b;
    let (c_st, c_lo) = c;
    let (dst_st, dst_lo) = dst;
    let dtype = x_lo.dtype();
    if b_lo.dtype() != dtype || c_lo.dtype() != dtype || dst_lo.dtype() != dtype {
        return Err(SynaptixError::Unsupported("ternary fused: dtype"));
    }
    if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
        return Err(SynaptixError::Unsupported("ternary fused: dtype"));
    }
    if x_lo.dims() != dst_lo.dims() || dst_lo.offset() != 0 {
        return Err(SynaptixError::Unsupported("ternary fused: формы/offset"));
    }
    let elem = dtype.bytes_for_numel(1);
    let vec_n: usize = 16 / elem.max(2);
    let numel = dst_lo.numel();
    let d = *dst_lo.dims().last().unwrap_or(&0);
    let aligned = |lo: &Layout| (lo.offset() * elem) % 16 == 0;
    let dense = |lo: &Layout| lo.strides().is_contiguous(lo.shape());
    let row_ok = |lo: &Layout| dense(lo) && lo.numel() == d && aligned(lo);
    if !x_lo.is_contiguous() || !aligned(x_lo) || numel % vec_n != 0 {
        return Err(SynaptixError::Unsupported("ternary fused: x"));
    }
    let (func, need_d) = match (&kind, dtype) {
        (TernaryFusedKind::FmaFlat, DType::F32) => (&kernels.fma_flat_f32, false),
        (TernaryFusedKind::FmaFlat, DType::F16) => (&kernels.fma_flat_f16, false),
        (TernaryFusedKind::FmaFlat, _) => (&kernels.fma_flat_bf16, false),
        (TernaryFusedKind::FmaRowb, DType::F32) => (&kernels.fma_rowb_f32, true),
        (TernaryFusedKind::FmaRowb, DType::F16) => (&kernels.fma_rowb_f16, true),
        (TernaryFusedKind::FmaRowb, _) => (&kernels.fma_rowb_bf16, true),
        (TernaryFusedKind::ModRowb, DType::F32) => (&kernels.mod_rowb_f32, true),
        (TernaryFusedKind::ModRowb, DType::F16) => (&kernels.mod_rowb_f16, true),
        (TernaryFusedKind::ModRowb, _) => (&kernels.mod_rowb_bf16, true),
        (TernaryFusedKind::ModFlat, DType::F32) => (&kernels.mod_flat_f32, false),
        (TernaryFusedKind::ModFlat, DType::F16) => (&kernels.mod_flat_f16, false),
        (TernaryFusedKind::ModFlat, _) => (&kernels.mod_flat_bf16, false),
    };
    match kind {
        TernaryFusedKind::FmaFlat => {
            if !(b_lo.is_contiguous() && aligned(b_lo) && b_lo.dims() == dst_lo.dims()
                && c_lo.is_contiguous() && aligned(c_lo) && c_lo.dims() == dst_lo.dims())
            {
                return Err(SynaptixError::Unsupported("fma flat: b/c"));
            }
        }
        TernaryFusedKind::FmaRowb => {
            if !(b_lo.is_contiguous() && aligned(b_lo) && b_lo.dims() == dst_lo.dims()
                && row_ok(c_lo) && d > 0 && d % vec_n == 0)
            {
                return Err(SynaptixError::Unsupported("fma rowb: b/c"));
            }
        }
        TernaryFusedKind::ModRowb => {
            if !(row_ok(b_lo) && row_ok(c_lo) && d > 0 && d % vec_n == 0) {
                return Err(SynaptixError::Unsupported("mod rowb: s/sh"));
            }
        }
        TernaryFusedKind::ModFlat => {
            if !(b_lo.is_contiguous() && aligned(b_lo) && b_lo.dims() == dst_lo.dims()
                && c_lo.is_contiguous() && aligned(c_lo) && c_lo.dims() == dst_lo.dims())
            {
                return Err(SynaptixError::Unsupported("mod flat: s/sh"));
            }
        }
    }
    let x_buf = x_st.as_cuda().ok_or(SynaptixError::Unsupported("ternary fused: x cuda"))?;
    let b_buf = b_st.as_cuda().ok_or(SynaptixError::Unsupported("ternary fused: b cuda"))?;
    let c_buf = c_st.as_cuda().ok_or(SynaptixError::Unsupported("ternary fused: c cuda"))?;
    let dst_buf = dst_st.as_cuda_mut().ok_or(SynaptixError::Unsupported("ternary fused: dst cuda"))?;
    let cfg = launch_cfg(numel.div_ceil(vec_n) as i64);
    let stream = synaptix_core::device::cuda::compute_stream_for(x_buf.stream(), x_buf.ordinal())?;
    unsafe {
        launch_ternary_fast(
            &stream, func, x_buf, b_buf, c_buf, dst_buf, dtype,
            numel as i64, x_lo.offset() as i64, b_lo.offset() as i64, c_lo.offset() as i64,
            need_d.then_some(d as i32), cfg,
        )
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn launch_ternary_fast(
    stream: &Arc<cudarc::driver::CudaStream>,
    func: &CudaFunction,
    x_buf: &CudaBuf,
    b_buf: &CudaBuf,
    c_buf: &CudaBuf,
    dst_buf: &mut CudaBuf,
    dtype: DType,
    numel: i64,
    x_off: i64,
    b_off: i64,
    c_off: i64,
    d: Option<i32>,
    cfg: LaunchConfig,
) -> Result<()> {
    #[allow(clippy::too_many_arguments)]
    unsafe fn go<T: cudarc::driver::DeviceRepr>(
        stream: &Arc<cudarc::driver::CudaStream>,
        func: &CudaFunction,
        x_buf: &CudaBuf,
        b_buf: &CudaBuf,
        c_buf: &CudaBuf,
        dst_buf: &mut CudaBuf,
        numel: i64,
        x_off: i64,
        b_off: i64,
        c_off: i64,
        d: Option<i32>,
        cfg: LaunchConfig,
    ) -> Result<()> {
        let elem = std::mem::size_of::<T>();
        let x_v = x_buf.slice().as_view();
        let x_t = x_v
            .transmute::<T>(x_buf.slice().len() / elem)
            .ok_or_else(|| SynaptixError::Cuda("ternary fast: transmute x".into()))?;
        let b_v = b_buf.slice().as_view();
        let b_t = b_v
            .transmute::<T>(b_buf.slice().len() / elem)
            .ok_or_else(|| SynaptixError::Cuda("ternary fast: transmute b".into()))?;
        let c_v = c_buf.slice().as_view();
        let c_t = c_v
            .transmute::<T>(c_buf.slice().len() / elem)
            .ok_or_else(|| SynaptixError::Cuda("ternary fast: transmute c".into()))?;
        let mut dst_v = dst_buf.slice_mut().as_view_mut();
        let mut dst_t = dst_v
            .transmute_mut::<T>(dst_v.len() / elem)
            .ok_or_else(|| SynaptixError::Cuda("ternary fast: transmute dst".into()))?;
        let mut builder = stream.launch_builder(func);
        builder.arg(&x_t).arg(&b_t).arg(&c_t).arg(&mut dst_t)
            .arg(&numel).arg(&x_off).arg(&b_off).arg(&c_off);
        if let Some(dd) = &d {
            builder.arg(dd);
        }
        builder
            .launch(cfg)
            .map_err(|e| SynaptixError::Cuda(format!("launch ternary fast: {e:?}")))?;
        Ok(())
    }
    match dtype {
        DType::F32 => go::<f32>(stream, func, x_buf, b_buf, c_buf, dst_buf, numel, x_off, b_off, c_off, d, cfg),
        DType::F16 => go::<half::f16>(stream, func, x_buf, b_buf, c_buf, dst_buf, numel, x_off, b_off, c_off, d, cfg),
        DType::BF16 => go::<half::bf16>(stream, func, x_buf, b_buf, c_buf, dst_buf, numel, x_off, b_off, c_off, d, cfg),
        _ => Err(SynaptixError::Unsupported("ternary fast: dtype")),
    }
}

pub(crate) unsafe fn launch_binary_fast(
    stream: &Arc<cudarc::driver::CudaStream>,
    func: &CudaFunction,
    a_buf: &CudaBuf,
    b_buf: &CudaBuf,
    dst_buf: &mut CudaBuf,
    dtype: DType,
    numel: i64,
    a_off: i64,
    b_off: i64,
    d: Option<i32>,
    op_code: i32,
    cfg: LaunchConfig,
) -> Result<()> {
    unsafe fn go<T: cudarc::driver::DeviceRepr>(
        stream: &Arc<cudarc::driver::CudaStream>,
        func: &CudaFunction,
        a_buf: &CudaBuf,
        b_buf: &CudaBuf,
        dst_buf: &mut CudaBuf,
        numel: i64,
        a_off: i64,
        b_off: i64,
        d: Option<i32>,
        op_code: i32,
        cfg: LaunchConfig,
    ) -> Result<()> {
        let elem = std::mem::size_of::<T>();
        let a_v = a_buf.slice().as_view();
        let a_t = a_v
            .transmute::<T>(a_buf.slice().len() / elem)
            .ok_or_else(|| SynaptixError::Cuda("binary fast: transmute a".into()))?;
        let b_v = b_buf.slice().as_view();
        let b_t = b_v
            .transmute::<T>(b_buf.slice().len() / elem)
            .ok_or_else(|| SynaptixError::Cuda("binary fast: transmute b".into()))?;
        let mut dst_v = dst_buf.slice_mut().as_view_mut();
        let mut dst_t = dst_v
            .transmute_mut::<T>(dst_v.len() / elem)
            .ok_or_else(|| SynaptixError::Cuda("binary fast: transmute dst".into()))?;
        let mut builder = stream.launch_builder(func);
        builder.arg(&a_t).arg(&b_t).arg(&mut dst_t).arg(&numel).arg(&a_off).arg(&b_off);
        if let Some(dd) = &d {
            builder.arg(dd);
        }
        builder.arg(&op_code);
        builder
            .launch(cfg)
            .map_err(|e| SynaptixError::Cuda(format!("launch binary fast: {e:?}")))?;
        Ok(())
    }
    match dtype {
        DType::F32 => go::<f32>(stream, func, a_buf, b_buf, dst_buf, numel, a_off, b_off, d, op_code, cfg),
        DType::F16 => go::<half::f16>(stream, func, a_buf, b_buf, dst_buf, numel, a_off, b_off, d, op_code, cfg),
        DType::BF16 => go::<half::bf16>(stream, func, a_buf, b_buf, dst_buf, numel, a_off, b_off, d, op_code, cfg),
        _ => Err(SynaptixError::Unsupported("binary fast: dtype")),
    }
}

pub(crate) unsafe fn launch_binary<T: cudarc::driver::DeviceRepr>(
    stream: &Arc<cudarc::driver::CudaStream>,
    func: &CudaFunction,
    a_buf: &CudaBuf,
    b_buf: &CudaBuf,
    dst_buf: &mut CudaBuf,
    params: BinaryParams,
    cfg: LaunchConfig,
) -> Result<()> {
    let elem = std::mem::size_of::<T>();
    let a_v = a_buf.slice().as_view();
    let a_t = a_v
        .transmute::<T>(a_buf.slice().len() / elem)
        .ok_or_else(|| SynaptixError::Cuda("binary: transmute a".into()))?;
    let b_v = b_buf.slice().as_view();
    let b_t = b_v
        .transmute::<T>(b_buf.slice().len() / elem)
        .ok_or_else(|| SynaptixError::Cuda("binary: transmute b".into()))?;
    let mut dst_v = dst_buf.slice_mut().as_view_mut();
    let mut dst_t = dst_v
        .transmute_mut::<T>(dst_v.len() / elem)
        .ok_or_else(|| SynaptixError::Cuda("binary: transmute dst".into()))?;
    let mut builder = stream.launch_builder(func);
    builder.arg(&a_t).arg(&b_t).arg(&mut dst_t).arg(&params);
    builder
        .launch(cfg)
        .map_err(|e| SynaptixError::Cuda(format!("launch binary: {e:?}")))?;
    Ok(())
}

pub fn run_cast(
    kernels: &ElementwiseKernels,
    src: (&Storage, &Layout),
    dst: (&mut Storage, &Layout),
) -> Result<()> {
    let (src_st, src_lo) = src;
    let (dst_st, dst_lo) = dst;
    if src_lo.dims() != dst_lo.dims() {
        return Err(SynaptixError::shape_mismatch(dst_lo.dims(), src_lo.dims()));
    }
    let src_buf = src_st
        .as_cuda()
        .ok_or(SynaptixError::Unsupported("cuda cast: src non-cuda"))?;
    let dst_buf = dst_st
        .as_cuda_mut()
        .ok_or(SynaptixError::Unsupported("cuda cast: dst non-cuda"))?;

    {
        let s_dt = src_lo.dtype();
        let d_dt = dst_lo.dtype();
        let func_flat = match (s_dt, d_dt) {
            (DType::F16, DType::BF16) => Some(&kernels.cast_flat_f16_bf16),
            (DType::BF16, DType::F16) => Some(&kernels.cast_flat_bf16_f16),
            (DType::F32, DType::BF16) => Some(&kernels.cast_flat_f32_bf16),
            (DType::BF16, DType::F32) => Some(&kernels.cast_flat_bf16_f32),
            (DType::F32, DType::F16) => Some(&kernels.cast_flat_f32_f16),
            (DType::F16, DType::F32) => Some(&kernels.cast_flat_f16_f32),
            _ => None,
        };
        if let Some(func) = func_flat {
            let elem_in = s_dt.bytes_for_numel(1);
            if dst_lo.offset() == 0
                && src_lo.is_contiguous()
                && (src_lo.offset() * elem_in) % 16 == 0
            {
                let numel = src_lo.numel();
                let cfg = launch_cfg(numel.div_ceil(8) as i64);
                let stream = synaptix_core::device::cuda::compute_stream_for(src_buf.stream(), src_buf.ordinal())?;
                let in_off: i64 = src_lo.offset() as i64;
                let numel_ll: i64 = numel as i64;
                let src_v = src_buf.slice().as_view();
                let mut dst_v = dst_buf.slice_mut().as_view_mut();
                let mut builder = stream.launch_builder(func);
                builder.arg(&src_v).arg(&mut dst_v).arg(&numel_ll).arg(&in_off);
                unsafe {
                    builder
                        .launch(cfg)
                        .map_err(|e| SynaptixError::Cuda(format!("launch cast flat: {e:?}")))?;
                }
                return Ok(());
            }
        }
    }

    let dims_i64: Vec<i64> = src_lo.dims().iter().map(|d| *d as i64).collect();
    let strides_i64: Vec<i64> = src_lo
        .strides()
        .as_slice()
        .iter()
        .map(|s| *s as i64)
        .collect();
    let params = CastParams {
        numel: src_lo.numel() as i64,
        in_offset: src_lo.offset() as i64,
        rank: src_lo.dims().len() as i32,
        dims: pad_to::<MAX_RANK>(&dims_i64)?,
        in_strides: pad_to::<MAX_RANK>(&strides_i64)?,
    };

    let stream = synaptix_core::device::cuda::compute_stream_for(src_buf.stream(), src_buf.ordinal())?;
    let cfg = launch_cfg(params.numel);

    let pair = (src_lo.dtype(), dst_lo.dtype());
    let func = match pair {
        (DType::F32, DType::F16) => &kernels.cast_f32_f16,
        (DType::F32, DType::BF16) => &kernels.cast_f32_bf16,
        (DType::F32, DType::F64) => &kernels.cast_f32_f64,
        (DType::F32, DType::U32) => &kernels.cast_f32_u32,
        (DType::F16, DType::F32) => &kernels.cast_f16_f32,
        (DType::F16, DType::BF16) => &kernels.cast_f16_bf16,
        (DType::BF16, DType::F32) => &kernels.cast_bf16_f32,
        (DType::BF16, DType::F16) => &kernels.cast_bf16_f16,
        (DType::F64, DType::F32) => &kernels.cast_f64_f32,
        (DType::U32, DType::F32) => &kernels.cast_u32_f32,
        (DType::U32, DType::I64) => &kernels.cast_u32_i64,
        (DType::I64, DType::U32) => &kernels.cast_i64_u32,
        _ => return Err(SynaptixError::Unsupported("cuda cast: dtype pair")),
    };

    unsafe {
        let src_p = src_buf.slice().as_view();
        let mut dst_p = dst_buf.slice_mut().as_view_mut();
        let mut builder = stream.launch_builder(func);
        builder.arg(&src_p).arg(&mut dst_p).arg(&params);
        builder
            .launch(cfg)
            .map_err(|e| SynaptixError::Cuda(format!("launch cast: {e:?}")))?;
    }
    Ok(())
}

pub(crate) fn unary_code(op: UnaryOp) -> (i32, f32, f32) {
    match op {
        UnaryOp::Identity => (26, 0.0, 0.0),
        UnaryOp::Neg => (0, 0.0, 0.0),
        UnaryOp::Abs => (1, 0.0, 0.0),
        UnaryOp::Sqrt => (2, 0.0, 0.0),
        UnaryOp::Sqr => (3, 0.0, 0.0),
        UnaryOp::Recip => (4, 0.0, 0.0),
        UnaryOp::Exp => (5, 0.0, 0.0),
        UnaryOp::Log => (6, 0.0, 0.0),
        UnaryOp::Sin => (7, 0.0, 0.0),
        UnaryOp::Cos => (8, 0.0, 0.0),
        UnaryOp::Silu => (9, 0.0, 0.0),
        UnaryOp::GeluTanh => (10, 0.0, 0.0),
        UnaryOp::Tanh => (11, 0.0, 0.0),
        UnaryOp::GeluExact => (22, 0.0, 0.0),
        UnaryOp::Clamp(lo, hi) => (12, lo, hi),
        UnaryOp::Powf(e) => (13, e, 0.0),
        UnaryOp::Affine(mul, add) => (14, mul, add),
        UnaryOp::Erf => (15, 0.0, 0.0),
        UnaryOp::Sigmoid => (16, 0.0, 0.0),
        UnaryOp::Relu => (17, 0.0, 0.0),
        UnaryOp::Relu2 => (18, 0.0, 0.0),
        UnaryOp::LeakyRelu(a) => (19, a, 0.0),
        UnaryOp::Sign => (20, 0.0, 0.0),
        UnaryOp::StepGtZero => (21, 0.0, 0.0),
        UnaryOp::Round => (23, 0.0, 0.0),
        UnaryOp::Floor => (24, 0.0, 0.0),
        UnaryOp::Ceil => (25, 0.0, 0.0),
    }
}

pub(crate) fn binary_code(op: BinaryOp) -> i32 {
    match op {
        BinaryOp::Add => 0,
        BinaryOp::Sub => 1,
        BinaryOp::Mul => 2,
        BinaryOp::Div => 3,
        BinaryOp::Max => 4,
        BinaryOp::Min => 5,
    }
}
