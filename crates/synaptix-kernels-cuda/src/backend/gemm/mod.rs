use synaptix_core::backend::Backend;
use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};
use synaptix_core::stream::Stream;
use synaptix_core::tensor::layout::Layout;
use synaptix_core::tensor::quant::QuantWeight;
use synaptix_core::tensor::storage::Storage;
use super::*;

impl CudaBackend {

    pub(super) fn matmul_impl(
        &self,
        lhs: (&Storage, &Layout),
        rhs: (&Storage, &Layout),
        dst: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        let (a_st, a_lo) = lhs;
        let (b_st, b_lo) = rhs;
        let (dst_st, _dst_lo) = dst;
        if !a_lo.is_contiguous() || !b_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let dtype = a_lo.dtype();
        let a_dims = a_lo.dims();
        let b_dims = b_lo.dims();
        let m = a_dims[a_dims.len() - 2];
        let k = a_dims[a_dims.len() - 1];
        let n = b_dims[b_dims.len() - 1];
        let batch = a_lo.numel() / (m * k);
        let batch_b = b_lo.numel() / (k * n);
        let b_broadcast = batch_b == 1 && batch > 1;

        let a_buf = a_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("matmul: a non-cuda"))?;
        let b_buf = b_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("matmul: b non-cuda"))?;
        let dst_buf = dst_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("matmul: dst non-cuda"))?;

        if matches!(dtype, DType::F16 | DType::BF16) {
            let ord = a_buf.ordinal();
            let ctx = a_buf.device().clone();
            let stream = synaptix_core::device::cuda::default_stream(ord)?;
            let kernels = crate::ops::gemm::dense::f16::GemmF16Kernels::for_context(&ctx)?;
            return crate::ops::gemm::dense::f16::gemm_nn_u8(
                &kernels,
                dtype,
                &stream,
                a_buf.slice(),
                b_buf.slice(),
                dst_buf.slice_mut(),
                m as u32,
                n as u32,
                k as u32,
                batch as u32,
                b_broadcast,
            );
        }

        if dtype == DType::F32 {
            let ord = a_buf.ordinal();
            let ctx = a_buf.device().clone();
            let stream = synaptix_core::device::cuda::default_stream(ord)?;
            let kernels = crate::ops::gemm::dense::f32::GemmF32Kernels::for_context(&ctx)?;
            return crate::ops::gemm::dense::f32::gemm_f32_nn_u8(
                &kernels,
                &stream,
                a_buf.slice(),
                b_buf.slice(),
                dst_buf.slice_mut(),
                m as u32,
                n as u32,
                k as u32,
                batch as u32,
                b_broadcast,
            );
        }

        let _ = (a_buf, b_buf, dst_buf, b_broadcast);
        Err(SynaptixError::Unsupported("dense matmul: dtype не поддержан (best_cu = F16/BF16/F32)"))
    }

    pub(super) fn linear_quant_impl(
        &self,
        x: (&Storage, &Layout),
        w: &QuantWeight,
        out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        let (x_st, x_lo) = x;
        let (out_st, out_lo) = out;
        if !x_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let x_buf = x_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("linear_quant: x non-cuda"))?;
        let ord = x_buf.ordinal();
        let ctx = synaptix_core::device::cuda::get(ord)?;
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let k = w.k();
        if k == 0 {
            return Err(SynaptixError::Unsupported("linear_quant: K=0"));
        }
        let m = (x_lo.numel() / k) as u32;
        let out_buf = out_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("linear_quant: out non-cuda"))?;

        let bf16 = x_lo.dtype() == DType::BF16;
        let caps = crate::runtime::caps::DeviceCaps::for_context(&ctx);

        if !caps.quant_native(w.dtype()) || w.dtype().is_block_quant() {
            return crate::ops::gemm::dispatch::quant_linear_generic(
                &ctx,
                &stream,
                x_buf.slice(),
                out_buf.slice_mut(),
                w,
                m,
                bf16,
            );
        }
        match w.dtype() {
            DType::NVFP4 if w.is_a16() && bf16 => {
                let gemv_k =
                    crate::ops::gemm::nvfp4::gemv::Nvfp4MmaGemvShufKernels::for_context_bf16(&ctx)?;
                crate::ops::gemm::dispatch::nvfp4_w4a16_linear_bf16(
                    &gemv_k,
                    &ctx,
                    &stream,
                    ord,
                    x_buf.slice(),
                    out_buf.slice_mut(),
                    w,
                    m,
                    out_lo.dtype() == DType::BF16,
                )
            }
            DType::NVFP4 => {
                let (gemm_k, gemv_k, quant_k) = if bf16 {
                    (
                        crate::ops::gemm::nvfp4::gemm::Nvfp4MmaGemmShufKernels::for_context_bf16(&ctx)?,
                        crate::ops::gemm::nvfp4::gemv::Nvfp4MmaGemvShufKernels::for_context_bf16(&ctx)?,
                        crate::ops::quant::mxfp8::Nvfp4QuantKernels::for_context_bf16(&ctx)?,
                    )
                } else {
                    (
                        crate::ops::gemm::nvfp4::gemm::Nvfp4MmaGemmShufKernels::for_context(&ctx)?,
                        crate::ops::gemm::nvfp4::gemv::Nvfp4MmaGemvShufKernels::for_context(&ctx)?,
                        crate::ops::quant::mxfp8::Nvfp4QuantKernels::for_context(&ctx)?,
                    )
                };
                crate::ops::gemm::dispatch::nvfp4_linear_f16(
                    &gemm_k,
                    &gemv_k,
                    &quant_k,
                    &ctx,
                    &stream,
                    ord,
                    x_buf.slice(),
                    out_buf.slice_mut(),
                    w,
                    m,
                    bf16,
                    None,
                    None,
                )?;
                Ok(())
            }

            DType::MXFP6 => {
                if m >= 1 && m <= 4 {
                    let gv = if bf16 {
                        crate::ops::gemm::mxfp6::gemv::GemvMxfp6Kernels::for_context_bf16(&ctx)?
                    } else {
                        crate::ops::gemm::mxfp6::gemv::GemvMxfp6Kernels::for_context(&ctx)?
                    };
                    let w_packed_arc = w.packed_arc().ok_or_else(|| {
                        SynaptixError::Cuda("linear_quant MXFP6: packed W освобождён".into())
                    })?;
                    let w_packed = w_packed_arc
                        .as_cuda()
                        .ok_or(SynaptixError::Unsupported("linear_quant MXFP6: packed W non-cuda"))?
                        .slice();
                    let w_scales = w
                        .scales()
                        .as_cuda()
                        .ok_or(SynaptixError::Unsupported("linear_quant MXFP6: scales W non-cuda"))?
                        .slice();
                    return crate::ops::gemm::mxfp6::gemv::gemv_mxfp6_a16_u8(
                        &gv,
                        &stream,
                        w_packed,
                        w_scales,
                        x_buf.slice(),
                        out_buf.slice_mut(),
                        w.n() as u32,
                        k as u32,
                        m,
                    );
                }
                let qk = if bf16 {
                    crate::ops::quant::mxfp8::Mxfp8QuantKernels::for_context_bf16(&ctx)?
                } else {
                    crate::ops::quant::mxfp8::Mxfp8QuantKernels::for_context(&ctx)?
                };
                crate::ops::gemm::dispatch::mxfp6_linear(
                    &qk,
                    &ctx,
                    &stream,
                    x_buf.slice(),
                    out_buf.slice_mut(),
                    w,
                    m,
                    bf16,
                )
            }

            DType::MXFP8 => {
                use half::f16;

                let nn = w.n();
                if k % 32 != 0 {
                    return Err(SynaptixError::Cuda(format!(
                        "linear_quant MXFP8: K={k} должно быть кратно 32"
                    )));
                }
                let qk = if bf16 {
                    crate::ops::quant::mxfp8::Mxfp8QuantKernels::for_context_bf16(&ctx)?
                } else {
                    crate::ops::quant::mxfp8::Mxfp8QuantKernels::for_context(&ctx)?
                };
                let w_packed_arc = w.packed_arc().ok_or_else(|| {
                    SynaptixError::Cuda("linear_quant MXFP8: packed W освобождён".into())
                })?;
                let w_packed = w_packed_arc
                    .as_cuda()
                    .ok_or(SynaptixError::Unsupported(
                        "linear_quant MXFP8: packed W non-cuda",
                    ))?
                    .slice();
                let w_scales = w
                    .scales()
                    .as_cuda()
                    .ok_or(SynaptixError::Unsupported(
                        "linear_quant MXFP8: scales W non-cuda",
                    ))?
                    .slice();

                let mk = (m as usize) * k;
                let mn = (m as usize) * nn;
                let out_f32 = out_lo.dtype() == DType::F32;

                if out_f32 {
                    let gv = if bf16 {
                        crate::ops::gemm::mxfp8::gemv::GemvMxfp8Kernels::for_context_bf16(&ctx)?
                    } else {
                        crate::ops::gemm::mxfp8::gemv::GemvMxfp8Kernels::for_context(&ctx)?
                    };
                    for r in 0..(m as usize) {
                        let x_off = x_lo.byte_offset() + r * k * 2;
                        let o_off = out_lo.byte_offset() + r * nn * 4;
                        let x_s = x_buf.slice().slice(x_off..x_off + k * 2);
                        let x_view = unsafe { x_s.transmute::<f16>(k) }.ok_or_else(|| {
                            SynaptixError::Cuda("linear_quant MXFP8 f32: transmute x".into())
                        })?;
                        let mut o_s = out_buf.slice_mut().slice_mut(o_off..o_off + nn * 4);
                        let mut out_view = unsafe { o_s.transmute_mut::<f32>(nn) }.ok_or_else(|| {
                            SynaptixError::Cuda("linear_quant MXFP8 f32: transmute out".into())
                        })?;
                        crate::ops::gemm::mxfp8::gemv::gemv_mxfp8_a16_f32out(
                            &gv, &stream, w_packed, w_scales, &x_view, &mut out_view, nn as u32, k as u32,
                        )?;
                    }
                    return Ok(());
                }

                if m as usize <= 4 && mxfp8_gemv_a16_on() {
                    let gv = if bf16 {
                        crate::ops::gemm::mxfp8::gemv::GemvMxfp8Kernels::for_context_bf16(&ctx)?
                    } else {
                        crate::ops::gemm::mxfp8::gemv::GemvMxfp8Kernels::for_context(&ctx)?
                    };
                    let x_view = unsafe { x_buf.slice().transmute::<f16>(mk) }.ok_or_else(|| {
                        SynaptixError::Cuda("linear_quant MXFP8: transmute x→f16".into())
                    })?;
                    let mut out_view =
                        unsafe { out_buf.slice_mut().transmute_mut::<f16>(mn) }.ok_or_else(|| {
                            SynaptixError::Cuda("linear_quant MXFP8: transmute out→f16".into())
                        })?;
                    crate::ops::gemm::mxfp8::gemv::gemv_mxfp8_a16(
                        &gv, &stream, w_packed, w_scales, &x_view, &mut out_view, nn as u32, k as u32, m as u32,
                    )?;
                    return Ok(());
                }
                {
                    let handled = crate::ops::gemm::dispatch::mxfp8_linear_tiled(
                        &qk,
                        &ctx,
                        &stream,
                        x_buf.slice(),
                        out_buf.slice_mut(),
                        w,
                        m,
                        bf16,
                    )?;
                    if !handled && bf16 {
                        return Err(SynaptixError::Unsupported(
                            "linear_quant MXFP8: BF16-активация вне tiled-формы",
                        ));
                    }
                    if !handled {
                        crate::ops::gemm::dispatch::mxfp8_linear_dequant_fallback(
                            &qk,
                            &ctx,
                            &stream,
                            x_buf.slice(),
                            out_buf.slice_mut(),
                            w,
                            m,
                        )?;
                    }
                }
                Ok(())
            }
            _ => Err(SynaptixError::Unsupported("linear_quant: dtype веса")),
        }
    }

    pub(super) fn linear_impl(
        &self,
        x: (&Storage, &Layout),
        w: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        let (x_st, x_lo) = x;
        let (w_st, w_lo) = w;
        let (out_st, out_lo) = out;
        let dtype = x_lo.dtype();
        let out_dt = out_lo.dtype();
        if w_lo.dtype() != dtype {
            return Err(SynaptixError::Unsupported(
                "cuda linear: dtype mismatch x/w",
            ));
        }

        let k = *x_lo
            .dims()
            .last()
            .ok_or(SynaptixError::Unsupported("cuda linear: x scalar"))?;
        let m = x_lo.numel() / k.max(1);
        if w_lo.dims().len() != 2 || w_lo.dims()[1] != k {
            return Err(SynaptixError::Unsupported("cuda linear: weight shape"));
        }
        if !x_lo.is_contiguous() || !w_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let n = w_lo.dims()[0];

        let x_buf = x_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda linear: x non-cuda"))?;
        let w_buf = w_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda linear: w non-cuda"))?;
        let out_buf = out_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda linear: out non-cuda"))?;
        let ctx = x_buf.device().clone();
        let ord = x_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;

        if out_dt == DType::F32 && dtype == DType::BF16 {
            let kernels = crate::ops::gemm::mma_gemv::MmaGemvKernels::for_context(&ctx)?;
            for r in 0..m {
                crate::ops::gemm::mma_gemv::gemv_bf16_f32out_u8(
                    &kernels,
                    &stream,
                    w_buf.slice(),
                    w_lo.byte_offset(),
                    x_buf.slice(),
                    x_lo.byte_offset() + r * k * 2,
                    out_buf.slice_mut(),
                    out_lo.byte_offset() + r * n * 4,
                    n as u32,
                    k as u32,
                )?;
            }
            return Ok(());
        }

        if out_dt != dtype {
            return Err(SynaptixError::Unsupported("cuda linear: out dtype mismatch"));
        }

        if m == 1 || m <= small_m_gemv_rows() {
            let kernels = crate::ops::gemm::mma_gemv::MmaGemvKernels::for_context(&ctx)?;
            let es = dtype.bytes_for_numel(1);
            for r in 0..m {
                crate::ops::gemm::mma_gemv::gemv_linear_u8(
                    &kernels,
                    &stream,
                    w_buf.slice(),
                    w_lo.byte_offset(),
                    x_buf.slice(),
                    x_lo.byte_offset() + r * k * es,
                    out_buf.slice_mut(),
                    out_lo.byte_offset() + r * n * es,
                    n as u32,
                    k as u32,
                    dtype,
                )?;
            }
            return Ok(());
        }

        if x_lo.offset() != 0 || w_lo.offset() != 0 {
            return Err(SynaptixError::Unsupported(
                "cuda linear M>1: nonzero offset → matmul path",
            ));
        }

        if dtype == DType::BF16 || dtype == DType::F16 {
            let bk = crate::ops::gemm::dense::bf16::BestGemmBf16Kernels::for_context(&ctx)?;
            let (w_s, x_s, out_s) = (w_buf.slice(), x_buf.slice(), out_buf.slice_mut());
            return if dtype == DType::BF16 {
                crate::ops::gemm::dense::bf16::best_gemm_bf16_linear_u8(
                    &bk, &stream, w_s, x_s, out_s, n as u32, k as u32, m as u32, None, None,
                )
            } else {
                crate::ops::gemm::dense::bf16::best_gemm_f16tn_linear_u8(
                    &bk, &stream, w_s, x_s, out_s, n as u32, k as u32, m as u32, None, None,
                )
            };
        }

        Err(SynaptixError::Unsupported(
            "cuda linear M>1: не BF16/F16 best_cu (F32 → matmul-fallback)",
        ))
    }

    pub(super) fn linear_epilogue_impl(
        &self,
        x: (&Storage, &Layout),
        w: (&Storage, &Layout),
        bias: Option<(&Storage, &Layout)>,
        residual: Option<(&Storage, &Layout)>,
        out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        let (x_st, x_lo) = x;
        let (w_st, w_lo) = w;
        let (out_st, _out_lo) = out;
        let dtype = x_lo.dtype();
        if !matches!(dtype, DType::BF16 | DType::F16) || w_lo.dtype() != dtype {
            return Err(SynaptixError::Unsupported("linear_epilogue: dtype"));
        }
        let k = *x_lo
            .dims()
            .last()
            .ok_or(SynaptixError::Unsupported("linear_epilogue: x scalar"))?;
        let m = x_lo.numel() / k.max(1);

        let few = m <= small_m_gemv_rows() && bias.is_none() && residual.is_none();
        if m <= 1 || few || w_lo.dims().len() != 2 || w_lo.dims()[1] != k {
            return Err(SynaptixError::Unsupported("linear_epilogue: shape/M"));
        }
        if !x_lo.is_contiguous() || !w_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        if x_lo.offset() != 0 || w_lo.offset() != 0 {
            return Err(SynaptixError::Unsupported("linear_epilogue: nonzero offset"));
        }
        let n = w_lo.dims()[0];
        let bias_v = match bias {
            Some((b_st, b_lo)) => {
                if b_lo.dtype() != dtype || !b_lo.is_contiguous() || b_lo.numel() != n {
                    return Err(SynaptixError::Unsupported("linear_epilogue: bias shape"));
                }
                Some(
                    b_st.as_cuda()
                        .ok_or(SynaptixError::Unsupported("linear_epilogue: bias non-cuda"))?,
                )
            }
            None => None,
        };
        let res_v = match residual {
            Some((r_st, r_lo)) => {
                if r_lo.dtype() != dtype || !r_lo.is_contiguous() || r_lo.numel() != m * n
                    || r_lo.offset() != 0
                {
                    return Err(SynaptixError::Unsupported("linear_epilogue: residual shape"));
                }
                Some(
                    r_st.as_cuda()
                        .ok_or(SynaptixError::Unsupported("linear_epilogue: residual non-cuda"))?,
                )
            }
            None => None,
        };
        let x_buf = x_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("linear_epilogue: x non-cuda"))?;
        let w_buf = w_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("linear_epilogue: w non-cuda"))?;
        let out_buf = out_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("linear_epilogue: out non-cuda"))?;
        let ctx = x_buf.device().clone();
        let ord = x_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let bk = crate::ops::gemm::dense::bf16::BestGemmBf16Kernels::for_context(&ctx)?;
        let (w_s, x_s, out_s) = (w_buf.slice(), x_buf.slice(), out_buf.slice_mut());
        let b_s = bias_v.map(|b| b.slice());
        let r_s = res_v.map(|r| r.slice());
        if dtype == DType::BF16 {
            crate::ops::gemm::dense::bf16::best_gemm_bf16_linear_u8(
                &bk, &stream, w_s, x_s, out_s, n as u32, k as u32, m as u32, b_s, r_s,
            )
        } else {
            crate::ops::gemm::dense::bf16::best_gemm_f16tn_linear_u8(
                &bk, &stream, w_s, x_s, out_s, n as u32, k as u32, m as u32, b_s, r_s,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn linear_quant_prequant_impl(
        &self,
        packed_x: &Storage,
        scales_x: &Storage,
        row_scale: Option<&Storage>,
        w: &QuantWeight,
        out: (&mut Storage, &Layout),
        m: usize,
        _stream: &Stream,
    ) -> Result<()> {
        let p_buf = packed_x
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("linear_quant_prequant: packed non-cuda"))?;
        let s_buf = scales_x
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("linear_quant_prequant: scales non-cuda"))?;
        let rs_buf = match row_scale {
            Some(rs) => Some(rs.as_cuda().ok_or(SynaptixError::Unsupported("linear_quant_prequant: row_scale non-cuda"))?),
            None => None,
        };
        let ord = p_buf.ordinal();
        let ctx = synaptix_core::device::cuda::get(ord)?;
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let out_buf = out
            .0
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("linear_quant_prequant: out non-cuda"))?;
        let out_bf16 = out.1.dtype() == DType::BF16;
        match w.dtype() {
            DType::NVFP4 => {
                let (gemm_k, gemv_k, quant_k) = if out_bf16 {
                    (
                        crate::ops::gemm::nvfp4::gemm::Nvfp4MmaGemmShufKernels::for_context_bf16(&ctx)?,
                        crate::ops::gemm::nvfp4::gemv::Nvfp4MmaGemvShufKernels::for_context_bf16(&ctx)?,
                        crate::ops::quant::mxfp8::Nvfp4QuantKernels::for_context_bf16(&ctx)?,
                    )
                } else {
                    (
                        crate::ops::gemm::nvfp4::gemm::Nvfp4MmaGemmShufKernels::for_context(&ctx)?,
                        crate::ops::gemm::nvfp4::gemv::Nvfp4MmaGemvShufKernels::for_context(&ctx)?,
                        crate::ops::quant::mxfp8::Nvfp4QuantKernels::for_context(&ctx)?,
                    )
                };
                crate::ops::gemm::dispatch::nvfp4_linear_f16(
                    &gemm_k,
                    &gemv_k,
                    &quant_k,
                    &ctx,
                    &stream,
                    ord,
                    p_buf.slice(),
                    out_buf.slice_mut(),
                    w,
                    m as u32,
                    out_bf16,
                    Some((p_buf.slice(), s_buf.slice())),
                    rs_buf.map(|b| b.slice()),
                )?;
                Ok(())
            }

            DType::MXFP8 if m == 1 => {
                let k = w.k();
                let nn = w.n();
                let gv = if out_bf16 {
                    crate::ops::gemm::mxfp8::gemv::GemvMxfp8Kernels::for_context_bf16(&ctx)?
                } else {
                    crate::ops::gemm::mxfp8::gemv::GemvMxfp8Kernels::for_context(&ctx)?
                };
                let w_packed_arc = w.packed_arc().ok_or_else(|| {
                    SynaptixError::Cuda("linear_quant_prequant MXFP8: packed W освобождён".into())
                })?;
                let w_packed = w_packed_arc
                    .as_cuda()
                    .ok_or(SynaptixError::Unsupported("linear_quant_prequant MXFP8: packed W non-cuda"))?
                    .slice();
                let w_scales = w
                    .scales()
                    .as_cuda()
                    .ok_or(SynaptixError::Unsupported("linear_quant_prequant MXFP8: scales W non-cuda"))?
                    .slice();
                if p_buf.slice().len() < k || s_buf.slice().len() < k / 32 {
                    return Err(SynaptixError::Unsupported(
                        "linear_quant_prequant MXFP8: пара активации короче K",
                    ));
                }
                let mut out_view =
                    unsafe { out_buf.slice_mut().transmute_mut::<half::f16>(nn) }.ok_or_else(|| {
                        SynaptixError::Cuda("linear_quant_prequant MXFP8: transmute out".into())
                    })?;
                crate::ops::gemm::mxfp8::gemv::gemv_mxfp8(
                    &gv,
                    &stream,
                    w_packed,
                    w_scales,
                    p_buf.slice(),
                    s_buf.slice(),
                    &mut out_view,
                    nn as u32,
                    k as u32,
                )
            }
            DType::MXFP6 => crate::ops::gemm::dispatch::mxfp6_linear_prequant(
                &ctx,
                &stream,
                p_buf.slice(),
                s_buf.slice(),
                out_buf.slice_mut(),
                w,
                m as u32,
                out_bf16,
            ),
            DType::MXFP8 => crate::ops::gemm::dispatch::mxfp8_linear_prequant(
                &ctx,
                &stream,
                p_buf.slice(),
                s_buf.slice(),
                out_buf.slice_mut(),
                w,
                m as u32,
                out_bf16,
            ),
            DType::Ggml(synaptix_core::quant::GgmlType::Ptq1_0) => crate::ops::gemm::dispatch::ptq1_0_linear_prequant(
                &ctx,
                &stream,
                p_buf.slice(),
                s_buf.slice(),
                out_buf.slice_mut(),
                w,
                m as u32,
                out_bf16,
            ),
            _ => Err(SynaptixError::Unsupported("linear_quant_prequant: unsupported weight dtype")),
        }
    }

    pub(super) fn linear_quant_swiglu_impl(
        &self,
        x: (&Storage, &Layout),
        w_gate: &QuantWeight,
        w_up: &QuantWeight,
        out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        let (x_st, x_lo) = x;
        let (out_st, _out_lo) = out;
        if !x_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let k = w_gate.k();
        if k == 0 || k != w_up.k() || w_gate.n() != w_up.n() {
            return Err(SynaptixError::Unsupported("linear_quant_swiglu: shape mismatch"));
        }
        let m = x_lo.numel() / k;
        if m != 1
            || w_gate.dtype() != DType::Ggml(synaptix_core::quant::GgmlType::Ptq1_0)
            || w_up.dtype() != DType::Ggml(synaptix_core::quant::GgmlType::Ptq1_0)
        {
            return Err(SynaptixError::Unsupported("linear_quant_swiglu: only Ptq1_0 M=1"));
        }
        let x_buf = x_st.as_cuda().ok_or(SynaptixError::Unsupported("linear_quant_swiglu: x non-cuda"))?;
        let out_buf = out_st.as_cuda_mut().ok_or(SynaptixError::Unsupported("linear_quant_swiglu: out non-cuda"))?;
        let wg_arc = w_gate.packed_arc().ok_or(SynaptixError::Unsupported("linear_quant_swiglu: wg packed missing"))?;
        let wu_arc = w_up.packed_arc().ok_or(SynaptixError::Unsupported("linear_quant_swiglu: wu packed missing"))?;
        let wg = wg_arc.as_cuda().ok_or(SynaptixError::Unsupported("linear_quant_swiglu: wg non-cuda"))?.slice();
        let wu = wu_arc.as_cuda().ok_or(SynaptixError::Unsupported("linear_quant_swiglu: wu non-cuda"))?.slice();
        let ord = x_buf.ordinal();
        let ctx = synaptix_core::device::cuda::get(ord)?;
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let bf16 = x_lo.dtype() == DType::BF16;
        let gk = if bf16 {
            crate::ops::quant::blockq::BlockqGemvKernels::for_context_bf16(&ctx)?
        } else {
            crate::ops::quant::blockq::BlockqGemvKernels::for_context(&ctx)?
        };
        let mut out_v = out_buf.slice_mut().as_view_mut();
        crate::ops::quant::blockq::blockq_ptq1_swiglu_m1(
            &gk,
            &stream,
            &wg.as_view(),
            &wu.as_view(),
            &x_buf.slice().as_view(),
            &mut out_v,
            w_gate.n() as u32,
            k as u32,
        )
    }

    pub(super) fn linear_quant_w4a16_grouped_impl(
        &self,
        x: (&Storage, &Layout),
        weights: &[&QuantWeight],
        outs: &mut [(&mut Storage, &Layout)],
        _stream: &Stream,
    ) -> Result<()> {
        let (x_st, x_lo) = x;
        if !x_lo.is_contiguous() || x_lo.dtype() != DType::BF16 {
            return Err(SynaptixError::Unsupported("linear_quant_w4a16_grouped: requires contiguous BF16"));
        }
        if weights.is_empty() || weights.len() > 3 || weights.len() != outs.len() {
            return Err(SynaptixError::Unsupported("linear_quant_w4a16_grouped: invalid group count"));
        }
        let k = weights[0].k();
        if k == 0 {
            return Err(SynaptixError::Unsupported("linear_quant_w4a16_grouped: K=0"));
        }
        let m = (x_lo.numel() / k) as u32;
        let x_buf = x_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("linear_quant_w4a16_grouped: x non-cuda"))?;
        let ord = x_buf.ordinal();
        let ctx = synaptix_core::device::cuda::get(ord)?;
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let out_bf16 = outs[0].1.dtype() == DType::BF16;
        let mut out_slices: Vec<&mut cudarc::driver::CudaSlice<u8>> = Vec::with_capacity(outs.len());
        for (o_st, _) in outs.iter_mut() {
            let ob = o_st
                .as_cuda_mut()
                .ok_or(SynaptixError::Unsupported("linear_quant_w4a16_grouped: out non-cuda"))?;
            out_slices.push(ob.slice_mut());
        }
        let gemv_k =
            crate::ops::gemm::nvfp4::gemv::Nvfp4MmaGemvShufKernels::for_context_bf16(&ctx)?;
        crate::ops::gemm::dispatch::nvfp4_w4a16_grouped_bf16(
            &gemv_k,
            &ctx,
            &stream,
            ord,
            x_buf.slice(),
            &mut out_slices,
            weights,
            m,
            out_bf16,
        )
    }

}
