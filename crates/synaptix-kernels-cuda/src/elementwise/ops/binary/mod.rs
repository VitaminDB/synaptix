
use synaptix_core::backend::BinaryOp;
use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};
use synaptix_core::tensor::layout::Layout;
use synaptix_core::tensor::storage::Storage;


const MAX_RANK: usize = 8;
const BLOCK: u32 = 256;

use super::kernels::*;
use super::ternary_cast::*;
pub fn run_binary(
    kernels: &ElementwiseKernels,
    op: BinaryOp,
    a: (&Storage, &Layout),
    b: (&Storage, &Layout),
    dst: (&mut Storage, &Layout),
) -> Result<()> {
    let (a_st, a_lo) = a;
    let (b_st, b_lo) = b;
    let (dst_st, dst_lo) = dst;
    if a_lo.dtype() != b_lo.dtype() || a_lo.dtype() != dst_lo.dtype() {
        return Err(SynaptixError::dtype_mismatch(a_lo.dtype(), dst_lo.dtype()));
    }
    if a_lo.dims() != dst_lo.dims() || b_lo.dims() != dst_lo.dims() {
        return Err(SynaptixError::shape_mismatch(dst_lo.dims(), a_lo.dims()));
    }
    let dtype = a_lo.dtype();
    let a_buf = a_st
        .as_cuda()
        .ok_or(SynaptixError::Unsupported("cuda binary: a non-cuda"))?;
    let b_buf = b_st
        .as_cuda()
        .ok_or(SynaptixError::Unsupported("cuda binary: b non-cuda"))?;
    let dst_buf = dst_st
        .as_cuda_mut()
        .ok_or(SynaptixError::Unsupported("cuda binary: dst non-cuda"))?;

    let op_code = binary_code(op);

    if matches!(dtype, DType::F32 | DType::F16 | DType::BF16) && dst_lo.offset() == 0 {
        let elem = dtype.bytes_for_numel(1);
        let vec_n: usize = 16 / elem.max(2);
        let numel = dst_lo.numel();
        let aligned = |lo: &Layout| (lo.offset() * elem) % 16 == 0;
        let func_flat = match dtype {
            DType::F32 => &kernels.binary_flat_f32,
            DType::F16 => &kernels.binary_flat_f16,
            _ => &kernels.binary_flat_bf16,
        };
        let func_rowb = match dtype {
            DType::F32 => &kernels.binary_rowb_f32,
            DType::F16 => &kernels.binary_rowb_f16,
            _ => &kernels.binary_rowb_bf16,
        };
        let d = *dst_lo.dims().last().unwrap_or(&0);
        let b_strides = b_lo.strides();
        let bs = b_strides.as_slice();

        let b_is_row = d > 0
            && d % vec_n == 0
            && *b_lo.dims().last().unwrap() == d
            && bs.last() == Some(&1)
            && bs[..bs.len() - 1]
                .iter()
                .zip(dst_lo.dims()[..bs.len() - 1].iter())
                .all(|(&s, &dim)| s == 0 || dim == 1);
        if a_lo.is_contiguous() && aligned(a_lo) && aligned(b_lo) {
            let cfg = launch_cfg(numel.div_ceil(vec_n) as i64);
            let stream = synaptix_core::device::cuda::compute_stream_for(a_buf.stream(), a_buf.ordinal())?;
            if b_lo.is_contiguous() && b_lo.dims() == a_lo.dims() {
                unsafe {
                    return launch_binary_fast(
                        &stream, func_flat, a_buf, b_buf, dst_buf, dtype,
                        numel as i64, a_lo.offset() as i64, b_lo.offset() as i64, None, op_code, cfg,
                    );
                }
            }
            if b_is_row {
                unsafe {
                    return launch_binary_fast(
                        &stream, func_rowb, a_buf, b_buf, dst_buf, dtype,
                        numel as i64, a_lo.offset() as i64, b_lo.offset() as i64,
                        Some(d as i32), op_code, cfg,
                    );
                }
            }

            let b_is_col = d > 0 && d % vec_n == 0 && bs.last() == Some(&0) && {
                let dims = dst_lo.dims();
                let mut expected = 1isize;
                let mut ok = true;
                for j in (0..bs.len() - 1).rev() {
                    if dims[j] != 1 {
                        if bs[j] != expected {
                            ok = false;
                            break;
                        }
                        expected *= dims[j] as isize;
                    }
                }
                ok
            };

            let b_is_scalar = !b_is_row
                && !b_is_col
                && numel > 0
                && numel <= i32::MAX as usize
                && bs.iter().zip(dst_lo.dims()).all(|(&s, &dim)| s == 0 || dim == 1);
            if b_is_scalar {
                let func_colb = match dtype {
                    DType::F32 => &kernels.binary_colb_f32,
                    DType::F16 => &kernels.binary_colb_f16,
                    _ => &kernels.binary_colb_bf16,
                };
                unsafe {
                    return launch_binary_fast(
                        &stream, func_colb, a_buf, b_buf, dst_buf, dtype,
                        numel as i64, a_lo.offset() as i64, b_lo.offset() as i64,
                        Some(numel as i32), op_code, cfg,
                    );
                }
            }
            if b_is_col {
                let func_colb = match dtype {
                    DType::F32 => &kernels.binary_colb_f32,
                    DType::F16 => &kernels.binary_colb_f16,
                    _ => &kernels.binary_colb_bf16,
                };
                unsafe {
                    return launch_binary_fast(
                        &stream, func_colb, a_buf, b_buf, dst_buf, dtype,
                        numel as i64, a_lo.offset() as i64, b_lo.offset() as i64,
                        Some(d as i32), op_code, cfg,
                    );
                }
            }
        }
    }

    let dims_i64: Vec<i64> = dst_lo.dims().iter().map(|d| *d as i64).collect();
    let a_strides_i64: Vec<i64> = a_lo
        .strides()
        .as_slice()
        .iter()
        .map(|s| *s as i64)
        .collect();
    let b_strides_i64: Vec<i64> = b_lo
        .strides()
        .as_slice()
        .iter()
        .map(|s| *s as i64)
        .collect();
    let params = BinaryParams {
        op_code,
        rank: dst_lo.dims().len() as i32,
        numel: dst_lo.numel() as i64,
        a_offset: a_lo.offset() as i64,
        b_offset: b_lo.offset() as i64,
        dims: pad_to::<MAX_RANK>(&dims_i64)?,
        a_strides: pad_to::<MAX_RANK>(&a_strides_i64)?,
        b_strides: pad_to::<MAX_RANK>(&b_strides_i64)?,
    };

    let func = match dtype {
        DType::F32 => &kernels.binary_f32,
        DType::F16 => &kernels.binary_f16,
        DType::BF16 => &kernels.binary_bf16,
        _ => return Err(SynaptixError::Unsupported("cuda binary: dtype")),
    };

    let stream = synaptix_core::device::cuda::compute_stream_for(a_buf.stream(), a_buf.ordinal())?;
    let cfg = launch_cfg(params.numel);

    unsafe {
        match dtype {
            DType::F32 => launch_binary::<f32>(&stream, func, a_buf, b_buf, dst_buf, params, cfg)?,
            DType::F16 => {
                launch_binary::<half::f16>(&stream, func, a_buf, b_buf, dst_buf, params, cfg)?
            }
            DType::BF16 => {
                launch_binary::<half::bf16>(&stream, func, a_buf, b_buf, dst_buf, params, cfg)?
            }
            _ => unreachable!(),
        }
    }
    Ok(())
}
