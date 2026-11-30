use std::sync::Arc;

use cudarc::driver::{
    CudaFunction, LaunchConfig, PushKernelArg,
};
use synaptix_core::backend::UnaryOp;
use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};
use synaptix_core::tensor::layout::Layout;
use synaptix_core::tensor::storage::{CudaBuf, Storage};


const MAX_RANK: usize = 8;
const BLOCK: u32 = 256;

use super::kernels::*;
use super::ternary_cast::*;
pub fn run_unary(
    kernels: &ElementwiseKernels,
    op: UnaryOp,
    src: (&Storage, &Layout),
    dst: (&mut Storage, &Layout),
) -> Result<()> {
    let (src_st, src_lo) = src;
    let (dst_st, dst_lo) = dst;
    if src_lo.dims() != dst_lo.dims() {
        return Err(SynaptixError::shape_mismatch(dst_lo.dims(), src_lo.dims()));
    }
    if src_lo.dtype() != dst_lo.dtype() {
        return Err(SynaptixError::dtype_mismatch(
            src_lo.dtype(),
            dst_lo.dtype(),
        ));
    }
    let dtype = src_lo.dtype();
    let src_buf = src_st
        .as_cuda()
        .ok_or(SynaptixError::Unsupported("cuda unary: src non-cuda"))?;
    let dst_buf = dst_st
        .as_cuda_mut()
        .ok_or(SynaptixError::Unsupported("cuda unary: dst non-cuda"))?;

    let (op_code, scalar_a, scalar_b) = unary_code(op);

    if matches!(dtype, DType::F32 | DType::F16 | DType::BF16)
        && dst_lo.offset() == 0
        && src_lo.is_contiguous()
        && (src_lo.offset() * dtype.bytes_for_numel(1)) % 16 == 0
    {
        let vec_n = 16 / dtype.bytes_for_numel(1).max(2);
        let numel = src_lo.numel();
        let func = match dtype {
            DType::F32 => &kernels.unary_flat_f32,
            DType::F16 => &kernels.unary_flat_f16,
            _ => &kernels.unary_flat_bf16,
        };
        let cfg = launch_cfg(numel.div_ceil(vec_n) as i64);
        let stream = synaptix_core::device::cuda::compute_stream_for(src_buf.stream(), src_buf.ordinal())?;
        unsafe {
            return launch_unary_fast(
                &stream, func, src_buf, dst_buf, dtype,
                numel as i64, src_lo.offset() as i64, op_code, scalar_a, scalar_b, cfg,
            );
        }
    }

    if matches!(dtype, DType::F32 | DType::F16 | DType::BF16) && dst_lo.offset() == 0 {
        let elem = dtype.bytes_for_numel(1);
        let vec_n = 16 / elem.max(2);
        let dims = src_lo.dims();
        let ss = src_lo.strides();
        let sss = ss.as_slice();
        let rank = dims.len();
        let d = *dims.last().unwrap_or(&0);
        let rows_ok = rank >= 2
            && rank - 1 <= MAX_RANK
            && d % vec_n == 0
            && sss.last() == Some(&1)
            && (src_lo.offset() * elem) % 16 == 0
            && sss[..rank - 1].iter().all(|&s| (s.unsigned_abs() * elem) % 16 == 0 && s >= 0);
        if rows_ok {
            let numel = src_lo.numel();
            let mut pdims = [0i32; MAX_RANK];
            let mut pstr = [0i32; MAX_RANK];
            for j in 0..rank - 1 {
                pdims[j] = dims[j] as i32;
                pstr[j] = sss[j] as i32;
            }
            let params = RowsParams {
                op_code,
                scalar_a,
                scalar_b,
                rank_outer: (rank - 1) as i32,
                d: d as i32,
                numel: numel as i64,
                in_offset: src_lo.offset() as i64,
                dims: pdims,
                strides: pstr,
            };
            let func = match dtype {
                DType::F32 => &kernels.unary_rows_f32,
                DType::F16 => &kernels.unary_rows_f16,
                _ => &kernels.unary_rows_bf16,
            };
            let cfg = launch_cfg(numel.div_ceil(vec_n) as i64);
            let stream = synaptix_core::device::cuda::compute_stream_for(src_buf.stream(), src_buf.ordinal())?;
            unsafe {
                return launch_unary_rows(&stream, func, src_buf, dst_buf, dtype, params, cfg);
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
    let params = UnaryParams {
        op_code,
        scalar_a,
        scalar_b,
        rank: src_lo.dims().len() as i32,
        numel: src_lo.numel() as i64,
        in_offset: src_lo.offset() as i64,
        dims: pad_to::<MAX_RANK>(&dims_i64)?,
        in_strides: pad_to::<MAX_RANK>(&strides_i64)?,
    };

    let func = match dtype {
        DType::F32 => &kernels.unary_f32,
        DType::F16 => &kernels.unary_f16,
        DType::BF16 => &kernels.unary_bf16,
        _ => return Err(SynaptixError::Unsupported("cuda unary: dtype")),
    };

    let stream = synaptix_core::device::cuda::compute_stream_for(src_buf.stream(), src_buf.ordinal())?;
    let cfg = launch_cfg(params.numel);

    unsafe {
        match dtype {
            DType::F32 => launch_unary::<f32>(&stream, func, src_buf, dst_buf, params, cfg)?,
            DType::F16 => launch_unary::<half::f16>(&stream, func, src_buf, dst_buf, params, cfg)?,
            DType::BF16 => {
                launch_unary::<half::bf16>(&stream, func, src_buf, dst_buf, params, cfg)?
            }
            _ => unreachable!(),
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
unsafe fn launch_unary_fast(
    stream: &Arc<cudarc::driver::CudaStream>,
    func: &CudaFunction,
    src_buf: &CudaBuf,
    dst_buf: &mut CudaBuf,
    dtype: DType,
    numel: i64,
    in_off: i64,
    op_code: i32,
    sa: f32,
    sb: f32,
    cfg: LaunchConfig,
) -> Result<()> {
    unsafe fn go<T: cudarc::driver::DeviceRepr>(
        stream: &Arc<cudarc::driver::CudaStream>,
        func: &CudaFunction,
        src_buf: &CudaBuf,
        dst_buf: &mut CudaBuf,
        numel: i64,
        in_off: i64,
        op_code: i32,
        sa: f32,
        sb: f32,
        cfg: LaunchConfig,
    ) -> Result<()> {
        let elem = std::mem::size_of::<T>();
        let src_v = src_buf.slice().as_view();
        let src_t = src_v
            .transmute::<T>(src_buf.slice().len() / elem)
            .ok_or_else(|| SynaptixError::Cuda("unary fast: transmute src".into()))?;
        let mut dst_v = dst_buf.slice_mut().as_view_mut();
        let mut dst_t = dst_v
            .transmute_mut::<T>(dst_v.len() / elem)
            .ok_or_else(|| SynaptixError::Cuda("unary fast: transmute dst".into()))?;
        let mut builder = stream.launch_builder(func);
        builder.arg(&src_t).arg(&mut dst_t).arg(&numel).arg(&in_off).arg(&op_code).arg(&sa).arg(&sb);
        builder
            .launch(cfg)
            .map_err(|e| SynaptixError::Cuda(format!("launch unary fast: {e:?}")))?;
        Ok(())
    }
    match dtype {
        DType::F32 => go::<f32>(stream, func, src_buf, dst_buf, numel, in_off, op_code, sa, sb, cfg),
        DType::F16 => go::<half::f16>(stream, func, src_buf, dst_buf, numel, in_off, op_code, sa, sb, cfg),
        DType::BF16 => go::<half::bf16>(stream, func, src_buf, dst_buf, numel, in_off, op_code, sa, sb, cfg),
        _ => Err(SynaptixError::Unsupported("unary fast: dtype")),
    }
}

unsafe fn launch_unary_rows(
    stream: &Arc<cudarc::driver::CudaStream>,
    func: &CudaFunction,
    src_buf: &CudaBuf,
    dst_buf: &mut CudaBuf,
    dtype: DType,
    params: RowsParams,
    cfg: LaunchConfig,
) -> Result<()> {
    unsafe fn go<T: cudarc::driver::DeviceRepr>(
        stream: &Arc<cudarc::driver::CudaStream>,
        func: &CudaFunction,
        src_buf: &CudaBuf,
        dst_buf: &mut CudaBuf,
        params: RowsParams,
        cfg: LaunchConfig,
    ) -> Result<()> {
        let elem = std::mem::size_of::<T>();
        let src_v = src_buf.slice().as_view();
        let src_t = src_v
            .transmute::<T>(src_buf.slice().len() / elem)
            .ok_or_else(|| SynaptixError::Cuda("unary rows: transmute src".into()))?;
        let mut dst_v = dst_buf.slice_mut().as_view_mut();
        let mut dst_t = dst_v
            .transmute_mut::<T>(dst_v.len() / elem)
            .ok_or_else(|| SynaptixError::Cuda("unary rows: transmute dst".into()))?;
        let mut builder = stream.launch_builder(func);
        builder.arg(&src_t).arg(&mut dst_t).arg(&params);
        builder
            .launch(cfg)
            .map_err(|e| SynaptixError::Cuda(format!("launch unary rows: {e:?}")))?;
        Ok(())
    }
    match dtype {
        DType::F32 => go::<f32>(stream, func, src_buf, dst_buf, params, cfg),
        DType::F16 => go::<half::f16>(stream, func, src_buf, dst_buf, params, cfg),
        DType::BF16 => go::<half::bf16>(stream, func, src_buf, dst_buf, params, cfg),
        _ => Err(SynaptixError::Unsupported("unary rows: dtype")),
    }
}

unsafe fn launch_unary<T: cudarc::driver::DeviceRepr>(
    stream: &Arc<cudarc::driver::CudaStream>,
    func: &CudaFunction,
    src_buf: &CudaBuf,
    dst_buf: &mut CudaBuf,
    params: UnaryParams,
    cfg: LaunchConfig,
) -> Result<()> {
    let src_v = src_buf.slice().as_view();
    let src_t = src_v
        .transmute::<T>(src_buf.slice().len() / std::mem::size_of::<T>())
        .ok_or_else(|| SynaptixError::Cuda("unary: transmute src".into()))?;
    let mut dst_v = dst_buf.slice_mut().as_view_mut();
    let mut dst_t = dst_v
        .transmute_mut::<T>(dst_v.len() / std::mem::size_of::<T>())
        .ok_or_else(|| SynaptixError::Cuda("unary: transmute dst".into()))?;
    let mut builder = stream.launch_builder(func);
    builder.arg(&src_t).arg(&mut dst_t).arg(&params);
    builder
        .launch(cfg)
        .map_err(|e| SynaptixError::Cuda(format!("launch unary: {e:?}")))?;
    Ok(())
}
