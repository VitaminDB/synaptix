use synaptix_core::backend::Backend;
use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};
use synaptix_core::stream::Stream;
use synaptix_core::tensor::layout::Layout;
use synaptix_core::tensor::storage::{CudaBuf, Storage};
use super::*;

impl CudaBackend {

    pub(super) fn quantize_nvfp4_impl(
        &self,
        w: (&Storage, &Layout),
        n: usize,
        k: usize,
        _stream: &Stream,
    ) -> Result<(Storage, Storage)> {
        use half::f16;
        let (w_st, w_lo) = w;
        if !w_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        if k % 64 != 0 || n % 16 != 0 {
            return Err(SynaptixError::Unsupported(
                "quantize_nvfp4: требуется N%16==0 и K%64==0",
            ));
        }
        let w_buf = w_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("quantize_nvfp4: w non-cuda"))?;
        let ord = w_buf.ordinal();
        let ctx = synaptix_core::device::cuda::get(ord)?;
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let quant_k = crate::ops::quant::mxfp8::Nvfp4QuantKernels::for_context(&ctx)?;

        let nk = n * k;
        let w_view = unsafe { w_buf.slice().transmute::<f16>(nk) }
            .ok_or_else(|| SynaptixError::Cuda("quantize_nvfp4: transmute w→f16".into()))?;

        let packed_bytes = nk / 2;
        let scales_bytes = crate::ops::quant::mxfp8::nvfp4_scale_buffer_size(n, k);
        let mut packed = stream
            .alloc_zeros::<u8>(packed_bytes)
            .map_err(|e| SynaptixError::Cuda(format!("quantize_nvfp4: alloc packed: {e:?}")))?;
        let mut scales = stream
            .alloc_zeros::<u8>(scales_bytes)
            .map_err(|e| SynaptixError::Cuda(format!("quantize_nvfp4: alloc scales: {e:?}")))?;
        crate::ops::quant::mxfp8::quantize_f16_to_nvfp4_view(
            &quant_k,
            &stream,
            &w_view,
            &mut packed,
            &mut scales,
            n as u32,
            k as u32,
        )?;

        let packed_st = Storage::Cuda(CudaBuf::new(ctx.clone(), stream.clone(), packed, ord));
        let scales_st = Storage::Cuda(CudaBuf::new(ctx, stream, scales, ord));
        Ok((packed_st, scales_st))
    }

    pub(super) fn quantize_mxfp6_impl(
        &self,
        w: (&Storage, &Layout),
        n: usize,
        k: usize,
        _stream: &Stream,
    ) -> Result<(Storage, Storage)> {
        let (w_st, w_lo) = w;
        if !w_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        if k % 32 != 0 {
            return Err(SynaptixError::Unsupported(
                "quantize_mxfp6: требуется K%32==0",
            ));
        }
        let dt = w_lo.dtype();
        if !matches!(dt, DType::F16 | DType::BF16) {
            return Err(SynaptixError::Unsupported("quantize_mxfp6: вход только F16/BF16"));
        }
        let w_buf = w_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("quantize_mxfp6: w non-cuda"))?;
        let ord = w_buf.ordinal();
        let ctx = synaptix_core::device::cuda::get(ord)?;
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let quant_k = crate::ops::quant::mxfp6::Mxfp6QuantKernels::for_context(&ctx)?;

        let nk = n * k;
        let n_blocks = (nk / 32) as u32;
        let off = w_lo.byte_offset();
        let src_v = w_buf.slice().slice(off..off + nk * 2);

        let mut packed = stream
            .alloc_zeros::<u8>(nk * 3 / 4)
            .map_err(|e| SynaptixError::Cuda(format!("quantize_mxfp6: alloc packed: {e:?}")))?;
        let mut scales = stream
            .alloc_zeros::<u8>(nk / 32)
            .map_err(|e| SynaptixError::Cuda(format!("quantize_mxfp6: alloc scales: {e:?}")))?;
        quant_k.quantize(&stream, &src_v, &mut packed, &mut scales, n_blocks, dt)?;

        let packed_st = Storage::Cuda(CudaBuf::new(ctx.clone(), stream.clone(), packed, ord));
        let scales_st = Storage::Cuda(CudaBuf::new(ctx, stream, scales, ord));
        Ok((packed_st, scales_st))
    }

    pub(super) fn mxfp6_dequant_impl(
        &self,
        packed: (&Storage, &Layout),
        scales: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        let (p_st, p_lo) = packed;
        let (s_st, s_lo) = scales;
        let (o_st, o_lo) = out;
        if !matches!(p_lo.dtype(), DType::MXFP6 | DType::U8) {
            return Err(SynaptixError::Unsupported("mxfp6_dequant: packed не MXFP6"));
        }
        let out_dt = o_lo.dtype();
        if !matches!(out_dt, DType::F16 | DType::BF16) {
            return Err(SynaptixError::Unsupported("mxfp6_dequant: выход только F16/BF16"));
        }
        if !p_lo.is_contiguous() || !s_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let dims = o_lo.dims();
        let k = *dims.last().ok_or(SynaptixError::Unsupported("mxfp6_dequant: пустая форма"))?;
        if k % 32 != 0 {
            return Err(SynaptixError::Unsupported("mxfp6_dequant: требуется K%32==0"));
        }
        let numel = o_lo.numel();
        let rows = numel / k;
        if s_lo.numel() != rows * (k / 32) {
            return Err(SynaptixError::Unsupported("mxfp6_dequant: форма масштабов/выхода"));
        }
        let p_buf = p_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("mxfp6_dequant: packed non-cuda"))?;
        let s_buf = s_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("mxfp6_dequant: scales non-cuda"))?;
        let ctx = p_buf.device().clone();
        let ord = p_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::ops::quant::mxfp6::Mxfp6QuantKernels::for_context(&ctx)?;
        let p_off = p_lo.byte_offset();
        let s_off = s_lo.byte_offset();
        let p_view = p_buf.slice().slice(p_off..p_off + numel * 3 / 4);
        let s_view = s_buf.slice().slice(s_off..s_off + rows * (k / 32));
        let o_buf = o_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("mxfp6_dequant: out non-cuda"))?;
        kernels.dequantize(&stream, &p_view, &s_view, o_buf.slice_mut(), (numel / 32) as u32, out_dt)
    }

    pub(super) fn quantize_mxfp8_impl(
        &self,
        w: (&Storage, &Layout),
        n: usize,
        k: usize,
        _stream: &Stream,
    ) -> Result<(Storage, Storage)> {
        use half::f16;
        let (w_st, w_lo) = w;
        if !w_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        if k % 32 != 0 {
            return Err(SynaptixError::Unsupported(
                "quantize_mxfp8: требуется K%32==0",
            ));
        }
        let w_buf = w_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("quantize_mxfp8: w non-cuda"))?;
        let ord = w_buf.ordinal();
        let ctx = synaptix_core::device::cuda::get(ord)?;
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let quant_k = if w_lo.dtype() == DType::BF16 {
            crate::ops::quant::mxfp8::Mxfp8QuantKernels::for_context_bf16(&ctx)?
        } else {
            crate::ops::quant::mxfp8::Mxfp8QuantKernels::for_context(&ctx)?
        };

        let nk = n * k;
        let w_view = unsafe { w_buf.slice().transmute::<f16>(nk) }
            .ok_or_else(|| SynaptixError::Cuda("quantize_mxfp8: transmute w→f16".into()))?;

        let mut packed = stream
            .alloc_zeros::<u8>(nk)
            .map_err(|e| SynaptixError::Cuda(format!("quantize_mxfp8: alloc packed: {e:?}")))?;
        let mut scales = stream
            .alloc_zeros::<u8>(n * (k / 32))
            .map_err(|e| SynaptixError::Cuda(format!("quantize_mxfp8: alloc scales: {e:?}")))?;
        crate::ops::quant::mxfp8::mxfp8_quant_natural(
            &quant_k,
            &stream,
            &w_view,
            &mut packed,
            &mut scales,
            n as u32,
            k as u32,
        )?;

        let packed_st = Storage::Cuda(CudaBuf::new(ctx.clone(), stream.clone(), packed, ord));
        let scales_st = Storage::Cuda(CudaBuf::new(ctx, stream, scales, ord));
        Ok((packed_st, scales_st))
    }

    pub(super) fn quantize_sq_impl(
        &self,
        w: (&Storage, &Layout),
        bits: u8,
        n: usize,
        k: usize,
        _stream: &Stream,
    ) -> Result<Storage> {
        let (w_st, w_lo) = w;
        if !w_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let (ctx, stream) = ctx_stream_of(w_st, "quantize_sq")?;
        let ord = w_st.as_cuda().map(|b| b.ordinal()).unwrap_or(0);
        let kernels = match w_lo.dtype() {
            DType::F16 => crate::ops::quant::sq::SqQuantKernels::for_context(&ctx)?,
            DType::BF16 => crate::ops::quant::sq::SqQuantKernels::for_context_bf16(&ctx)?,
            _ => return Err(SynaptixError::Unsupported("quantize_sq: вход только F16/BF16")),
        };
        let bytes = n * synaptix_core::quant::sq::row_bytes(bits, k);
        let mut out = stream
            .alloc_zeros::<u8>(bytes)
            .map_err(|e| SynaptixError::Cuda(format!("quantize_sq: alloc: {e:?}")))?;
        let src = w_st.as_cuda().ok_or(SynaptixError::Unsupported("quantize_sq: w non-cuda"))?.slice();
        let off = w_lo.byte_offset();
        let src_v = src.slice(off..off + n * k * 2);
        let mut out_v = out.as_view_mut();
        crate::ops::quant::sq::sq_quant(&kernels, &stream, &src_v, &mut out_v, bits, n as u32, k as u32)?;
        Ok(Storage::Cuda(CudaBuf::new(ctx, stream, out, ord)))
    }

    pub(super) fn quantize_ggml_impl(
        &self,
        w: (&Storage, &Layout),
        ty: synaptix_core::quant::ggml::GgmlType,
        imp: Option<&[f32]>,
        n: usize,
        k: usize,
        _stream: &Stream,
    ) -> Result<Storage> {
        use synaptix_core::quant::ggml::GgmlType;
        if ty != GgmlType::Iq3S128 {
            return Err(SynaptixError::Unsupported("quantize_ggml на карте: только IQ3_S-128"));
        }
        let (w_st, w_lo) = w;
        if !w_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let (ctx, stream) = ctx_stream_of(w_st, "quantize_ggml")?;
        let ord = w_st.as_cuda().map(|b| b.ordinal()).unwrap_or(0);
        let kernels = match w_lo.dtype() {
            DType::F16 => crate::ops::quant::iq3s128::Iq3s128QuantKernels::for_context(&ctx)?,
            DType::BF16 => crate::ops::quant::iq3s128::Iq3s128QuantKernels::for_context_bf16(&ctx)?,
            _ => return Err(SynaptixError::Unsupported("quantize_ggml: вход только F16/BF16")),
        };
        let mut out = stream
            .alloc_zeros::<u8>(n * ty.bytes_for(k))
            .map_err(|e| SynaptixError::Cuda(format!("quantize_ggml: alloc: {e:?}")))?;
        let imp_dev = match imp {
            Some(h) => Some(stream.clone_htod(h).map_err(|e| SynaptixError::Cuda(format!("quantize_ggml: важность: {e:?}")))?),
            None => None,
        };
        let src = w_st.as_cuda().ok_or(SynaptixError::Unsupported("quantize_ggml: w non-cuda"))?.slice();
        let off = w_lo.byte_offset();
        let src_v = src.slice(off..off + n * k * 2);
        let mut out_v = out.as_view_mut();
        crate::ops::quant::iq3s128::iq3s128_quant(&kernels, &stream, &src_v, imp_dev.as_ref(), &mut out_v, n as u32, k as u32)?;
        Ok(Storage::Cuda(CudaBuf::new(ctx, stream, out, ord)))
    }

    pub(super) fn nvfp4_encode_rows_impl(&self, w: (&Storage, &Layout), a: &synaptix_core::backend::Nvfp4EncodeArgs<'_>, _stream: &Stream) -> Result<(Vec<u8>, Vec<u8>, Storage)> {
        let (w_st, w_lo) = w;
        if !w_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        if w_lo.dtype() != DType::F32 {
            return Err(SynaptixError::Unsupported("nvfp4_encode_rows: вход только F32"));
        }
        let (ctx, stream) = ctx_stream_of(w_st, "nvfp4_encode_rows")?;
        let ord = w_st.as_cuda().map(|b| b.ordinal()).unwrap_or(0);
        let kernels = crate::ops::quant::nvfp4::Nvfp4EncodeKernels::for_context(&ctx, &stream)?;
        let src = w_st.as_cuda().ok_or(SynaptixError::Unsupported("nvfp4_encode_rows: w не на карте"))?.slice();
        let off = w_lo.byte_offset();
        let bytes = src.slice(off..off + a.n * a.width * 4);

        let view = unsafe { bytes.transmute::<f32>(a.n * a.width) }.ok_or(SynaptixError::Unsupported("nvfp4_encode_rows: вид f32"))?;
        let (p, s, deq) = crate::ops::quant::nvfp4::nvfp4_encode_rows(&kernels, &stream, &view, a)?;
        Ok((p, s, Storage::Cuda(CudaBuf::new(ctx, stream, deq, ord))))
    }

    pub(super) fn nvfp4_dequant_impl(
        &self,
        packed: &Storage,
        scales: &Storage,
        out: (&mut Storage, &Layout),
        n: usize,
        k: usize,
        _stream: &Stream,
    ) -> Result<()> {
        let (out_st, out_lo) = out;
        let (ctx, stream) = ctx_stream_of(packed, "nvfp4_dequant")?;
        let kernels = match out_lo.dtype() {
            DType::F16 => crate::ops::quant::blockq::BlockqDequantKernels::for_context(&ctx)?,
            DType::BF16 => crate::ops::quant::blockq::BlockqDequantKernels::for_context_bf16(&ctx)?,
            _ => return Err(SynaptixError::Unsupported("nvfp4_dequant: выход только F16/BF16")),
        };
        let p = packed.as_cuda().ok_or(SynaptixError::Unsupported("nvfp4_dequant: packed не на карте"))?.slice();
        let s = scales.as_cuda().ok_or(SynaptixError::Unsupported("nvfp4_dequant: scales не на карте"))?.slice();
        let dst = out_st.as_cuda_mut().ok_or(SynaptixError::Unsupported("nvfp4_dequant: out не на карте"))?.slice_mut();
        let mut dst_v = dst.as_view_mut();
        crate::ops::quant::blockq::blockq_dequant_band_syn(
            &kernels,
            &stream,
            DType::NVFP4,
            &p.as_view(),
            &s.as_view(),
            &mut dst_v,
            n as u32,
            k as u32,
            0,
        )
    }

    pub(super) fn nvfp4_quantize_act_impl(
        &self,
        x: (&Storage, &Layout),
        packed_out: (&mut Storage, &Layout),
        scales_out: (&mut Storage, &Layout),
        m: usize,
        k: usize,
        _stream: &Stream,
    ) -> Result<()> {
        require_quant_native(x.0, DType::NVFP4, "nvfp4_quantize_act: карта без FP4 MMA")?;
        let (x_st, x_lo) = x;
        if !x_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let x_buf = x_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("nvfp4_quantize_act: x non-cuda"))?;
        let ord = x_buf.ordinal();
        let ctx = synaptix_core::device::cuda::get(ord)?;
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let quant_k = match x_lo.dtype() {
            DType::F16 => crate::ops::quant::mxfp8::Nvfp4QuantKernels::for_context(&ctx)?,
            DType::BF16 => crate::ops::quant::mxfp8::Nvfp4QuantKernels::for_context_bf16(&ctx)?,
            _ => return Err(SynaptixError::Unsupported("nvfp4_quantize_act: x не F16/BF16")),
        };
        let p_buf = packed_out
            .0
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("nvfp4_quantize_act: packed non-cuda"))?;
        let p_slice = p_buf.slice_mut();
        let s_buf = scales_out
            .0
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("nvfp4_quantize_act: scales non-cuda"))?;
        crate::ops::gemm::dispatch::nvfp4_quantize_act(
            &quant_k,
            &stream,
            x_buf.slice(),
            x_lo.byte_offset(),
            p_slice,
            s_buf.slice_mut(),
            m as u32,
            k as u32,
        )
    }

    pub(super) fn silu_mul_quant_nvfp4_impl(
        &self,
        x: (&Storage, &Layout),
        packed_out: (&mut Storage, &Layout),
        scales_out: (&mut Storage, &Layout),
        m: usize,
        k: usize,
        inv_pre: f32,
        stream: &Stream,
    ) -> Result<()> {
        require_quant_native(x.0, DType::NVFP4, "silu_mul_quant_nvfp4: карта без FP4 MMA")?;
        act_mul_quant_nvfp4_cuda(x, packed_out, scales_out, m, k, inv_pre, 0, stream)
    }

    pub(super) fn gelu_tanh_mul_quant_nvfp4_impl(
        &self,
        x: (&Storage, &Layout),
        packed_out: (&mut Storage, &Layout),
        scales_out: (&mut Storage, &Layout),
        m: usize,
        k: usize,
        inv_pre: f32,
        stream: &Stream,
    ) -> Result<()> {
        require_quant_native(x.0, DType::NVFP4, "gelu_tanh_mul_quant_nvfp4: карта без FP4 MMA")?;
        act_mul_quant_nvfp4_cuda(x, packed_out, scales_out, m, k, inv_pre, 1, stream)
    }

    pub(super) fn rms_mod_quant_nvfp4_impl(
        &self,
        x: (&Storage, &Layout),
        scale: (&Storage, &Layout),
        shift: (&Storage, &Layout),
        y: (&mut Storage, &Layout),
        packed_out: &mut Storage,
        scales_out: &mut Storage,
        m: usize,
        k: usize,
        eps: f32,
        kind: u8,
        mod_div: usize,
        _stream: &Stream,
    ) -> Result<()> {
        require_quant_native(x.0, DType::NVFP4, "rms_mod_quant_nvfp4: карта без FP4 MMA")?;
        let kind = match kind {
            0 => crate::ops::norm::rms_mod_quant::NormQuantKind::RmsMod,
            1 => crate::ops::norm::rms_mod_quant::NormQuantKind::LnMod,
            2 => crate::ops::norm::rms_mod_quant::NormQuantKind::RmsW { qwen: false },
            3 => crate::ops::norm::rms_mod_quant::NormQuantKind::RmsW { qwen: true },
            other => {
                return Err(SynaptixError::Cuda(format!(
                    "rms_mod_quant: неизвестный kind {other}"
                )))
            }
        };
        let (x_st, x_lo) = x;
        let (s_st, s_lo) = scale;
        let (b_st, b_lo) = shift;
        if !x_lo.is_contiguous() || !s_lo.is_contiguous() || !b_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let dt = x_lo.dtype();
        let x_buf = x_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("rms_mod_quant: x non-cuda"))?;
        let s_buf = s_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("rms_mod_quant: scale non-cuda"))?;
        let b_buf = b_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("rms_mod_quant: shift non-cuda"))?;
        let ord = x_buf.ordinal();
        let ctx = synaptix_core::device::cuda::get(ord)?;
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::ops::norm::rms_mod_quant::RmsModQuantKernels::for_context(&ctx)?;
        let x_off = x_lo.byte_offset();
        let s_off = s_lo.byte_offset();
        let b_off = b_lo.byte_offset();
        let (x_sl, s_sl, b_sl) = (x_buf.slice(), s_buf.slice(), b_buf.slice());
        let y_buf = y
            .0
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("rms_mod_quant: y non-cuda"))?;
        let y_sl = y_buf.slice_mut();
        let p_buf = packed_out
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("rms_mod_quant: packed non-cuda"))?;
        let p_sl = p_buf.slice_mut();
        let sc_buf = scales_out
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("rms_mod_quant: scales non-cuda"))?;
        crate::ops::norm::rms_mod_quant::run_rms_mod_quant_u8(
            &kernels,
            &stream,
            x_sl,
            x_off,
            s_sl,
            s_off,
            b_sl,
            b_off,
            y_sl,
            p_sl,
            sc_buf.slice_mut(),
            m as u32,
            k as u32,
            eps,
            dt,
            kind,
            mod_div as u32,
            false,
        )
    }

    pub(super) fn rms_segmod_quant_impl(
        &self,
        x: (&Storage, &Layout),
        scale: (&Storage, &Layout),
        shift: (&Storage, &Layout),
        ridx: (&Storage, &Layout),
        packed_out: &mut Storage,
        scales_out: &mut Storage,
        m: usize,
        k: usize,
        table_rows: usize,
        eps: f32,
        mxfp8: bool,
        _stream: &Stream,
    ) -> Result<()> {
        let fmt = if mxfp8 { DType::MXFP8 } else { DType::NVFP4 };
        require_quant_native(x.0, fmt, "rms_segmod_quant: карта без block-scale MMA")?;
        for lo in [x.1, scale.1, shift.1, ridx.1] {
            if !lo.strides().is_contiguous(lo.shape()) {
                return Err(SynaptixError::NonContiguous);
            }
        }
        fn buf(st: &Storage) -> Result<&synaptix_core::tensor::storage::CudaBuf> {
            st.as_cuda().ok_or(SynaptixError::Unsupported("rms_segmod_quant: non-cuda"))
        }
        let x_buf = buf(x.0)?;
        let ord = x_buf.ordinal();
        let ctx = synaptix_core::device::cuda::get(ord)?;
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::ops::norm::rms_mod_quant::RmsModQuantKernels::for_context(&ctx)?;
        let (s_buf, b_buf, r_buf) = (buf(scale.0)?, buf(shift.0)?, buf(ridx.0)?);
        let p_buf = packed_out.as_cuda_mut().ok_or(SynaptixError::Unsupported("rms_segmod_quant: packed non-cuda"))?;
        let p_sl = p_buf.slice_mut();
        let sc_buf = scales_out.as_cuda_mut().ok_or(SynaptixError::Unsupported("rms_segmod_quant: scales non-cuda"))?;
        crate::ops::norm::rms_mod_quant::run_rms_segmod_quant_u8(
            &kernels,
            &stream,
            (x_buf.slice(), x.1.byte_offset()),
            (s_buf.slice(), scale.1.byte_offset()),
            (b_buf.slice(), shift.1.byte_offset()),
            table_rows,
            (r_buf.slice(), ridx.1.byte_offset()),
            p_sl,
            sc_buf.slice_mut(),
            m as u32,
            k as u32,
            eps,
            x.1.dtype(),
            mxfp8,
        )
    }

    pub(super) fn gate_residual_seg_impl(
        &self,
        x: (&Storage, &Layout),
        y: (&Storage, &Layout),
        g: (&Storage, &Layout),
        ridx: (&Storage, &Layout),
        out: &mut Storage,
        m: usize,
        d: usize,
        table_rows: usize,
        _stream: &Stream,
    ) -> Result<()> {
        for lo in [x.1, y.1, g.1, ridx.1] {
            if !lo.is_contiguous() {
                return Err(SynaptixError::NonContiguous);
            }
        }
        fn buf(st: &Storage) -> Result<&synaptix_core::tensor::storage::CudaBuf> {
            st.as_cuda().ok_or(SynaptixError::Unsupported("gate_residual_seg: non-cuda"))
        }
        let x_buf = buf(x.0)?;
        let ord = x_buf.ordinal();
        let ctx = synaptix_core::device::cuda::get(ord)?;
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let k = crate::ops::norm::seg_mod::SegModKernels::for_context(&ctx)?;
        let (y_buf, g_buf, r_buf) = (buf(y.0)?, buf(g.0)?, buf(ridx.0)?);
        let o_buf = out.as_cuda_mut().ok_or(SynaptixError::Unsupported("gate_residual_seg: out non-cuda"))?;
        crate::ops::norm::seg_mod::gate_residual_seg(
            &k,
            &stream,
            (x_buf.slice(), x.1.byte_offset()),
            (y_buf.slice(), y.1.byte_offset()),
            (g_buf.slice(), g.1.byte_offset(), table_rows),
            (r_buf.slice(), ridx.1.byte_offset()),
            o_buf.slice_mut(),
            m,
            d,
            x.1.dtype(),
        )
    }

    pub(super) fn silu_mul_quant_mxfp8_impl(
        &self,
        x: (&Storage, &Layout),
        packed_out: &mut Storage,
        scales_out: &mut Storage,
        m: usize,
        f: usize,
        _stream: &Stream,
    ) -> Result<()> {
        if !x.1.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let x_buf = x.0.as_cuda().ok_or(SynaptixError::Unsupported("silu_mul_quant_mxfp8: non-cuda"))?;
        let ord = x_buf.ordinal();
        let ctx = synaptix_core::device::cuda::get(ord)?;
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let k = crate::ops::norm::seg_mod::SegModKernels::for_context(&ctx)?;
        let p = packed_out.as_cuda_mut().ok_or(SynaptixError::Unsupported("silu_mul_quant_mxfp8: packed non-cuda"))?;
        let p_sl = p.slice_mut();
        let s = scales_out.as_cuda_mut().ok_or(SynaptixError::Unsupported("silu_mul_quant_mxfp8: scales non-cuda"))?;
        crate::ops::norm::seg_mod::silu_mul_quant_mxfp8(&k, &stream, (x_buf.slice(), x.1.byte_offset()), p_sl, s.slice_mut(), m, f, x.1.dtype())
    }

    pub(super) fn nvfp4_prescale_quant_impl(
        &self,
        x: (&Storage, &Layout),
        packed_out: &mut Storage,
        scales_out: &mut Storage,
        scale_out: &mut Storage,
        m: usize,
        k: usize,
        target: f32,
        _stream: &Stream,
    ) -> Result<()> {
        require_quant_native(x.0, DType::NVFP4, "nvfp4_prescale_quant: карта без FP4 MMA")?;
        if !x.1.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let x_buf = x.0.as_cuda().ok_or(SynaptixError::Unsupported("nvfp4_prescale_quant: non-cuda"))?;
        let ord = x_buf.ordinal();
        let ctx = synaptix_core::device::cuda::get(ord)?;
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let qk = match x.1.dtype() {
            DType::BF16 => crate::ops::quant::mxfp8::Nvfp4QuantKernels::for_context_bf16(&ctx)?,
            DType::F16 => crate::ops::quant::mxfp8::Nvfp4QuantKernels::for_context(&ctx)?,
            _ => return Err(SynaptixError::Unsupported("nvfp4_prescale_quant: dtype")),
        };
        let n = m * k;
        let off = x.1.byte_offset();
        let xv = unsafe { x_buf.slice().slice(off..off + n * 2).transmute::<half::f16>(n) }
            .ok_or_else(|| SynaptixError::Cuda("nvfp4_prescale_quant: transmute".into()))?;
        let p = packed_out.as_cuda_mut().ok_or(SynaptixError::Unsupported("nvfp4_prescale_quant: packed"))?;
        let p_sl = p.slice_mut();
        let sc = scales_out.as_cuda_mut().ok_or(SynaptixError::Unsupported("nvfp4_prescale_quant: scales"))?;
        let sc_sl = sc.slice_mut();
        let so = scale_out.as_cuda_mut().ok_or(SynaptixError::Unsupported("nvfp4_prescale_quant: scale"))?;
        crate::ops::quant::mxfp8::nvfp4_prescale_quant(&qk, &stream, &xv, p_sl, sc_sl, so.slice_mut(), m as u32, k as u32, target)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn silu_mul_nvfp4_prescale_quant_impl(
        &self,
        gate: (&Storage, &Layout),
        up: (&Storage, &Layout),
        packed_out: &mut Storage,
        scales_out: &mut Storage,
        scale_out: &mut Storage,
        m: usize,
        k: usize,
        target: f32,
        _stream: &Stream,
    ) -> Result<()> {
        require_quant_native(gate.0, DType::NVFP4, "silu_mul_nvfp4_prescale_quant: карта без FP4 MMA")?;
        if !gate.1.is_contiguous() || !up.1.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let g_buf = gate.0.as_cuda().ok_or(SynaptixError::Unsupported("silu_mul_nvfp4_prescale_quant: non-cuda"))?;
        let u_buf = up.0.as_cuda().ok_or(SynaptixError::Unsupported("silu_mul_nvfp4_prescale_quant: non-cuda"))?;
        let ord = g_buf.ordinal();
        let ctx = synaptix_core::device::cuda::get(ord)?;
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let qk = match gate.1.dtype() {
            DType::BF16 => crate::ops::quant::mxfp8::Nvfp4QuantKernels::for_context_bf16(&ctx)?,
            DType::F16 => crate::ops::quant::mxfp8::Nvfp4QuantKernels::for_context(&ctx)?,
            _ => return Err(SynaptixError::Unsupported("silu_mul_nvfp4_prescale_quant: dtype")),
        };
        let n = m * k;
        let goff = gate.1.byte_offset();
        let uoff = up.1.byte_offset();
        let gv = unsafe { g_buf.slice().slice(goff..goff + n * 2).transmute::<half::f16>(n) }
            .ok_or_else(|| SynaptixError::Cuda("silu_mul_nvfp4_prescale_quant: transmute gate".into()))?;
        let uv = unsafe { u_buf.slice().slice(uoff..uoff + n * 2).transmute::<half::f16>(n) }
            .ok_or_else(|| SynaptixError::Cuda("silu_mul_nvfp4_prescale_quant: transmute up".into()))?;
        let p = packed_out.as_cuda_mut().ok_or(SynaptixError::Unsupported("silu_mul_nvfp4_prescale_quant: packed"))?;
        let sc = scales_out.as_cuda_mut().ok_or(SynaptixError::Unsupported("silu_mul_nvfp4_prescale_quant: scales"))?;
        let so = scale_out.as_cuda_mut().ok_or(SynaptixError::Unsupported("silu_mul_nvfp4_prescale_quant: scale"))?;
        crate::ops::quant::mxfp8::silu_mul_nvfp4_prescale_quant(
            &qk,
            &stream,
            &gv,
            &uv,
            p.slice_mut(),
            sc.slice_mut(),
            so.slice_mut(),
            m as u32,
            k as u32,
            target,
        )
    }

    pub(super) fn rms_mod_quant_mxfp8_impl(
        &self,
        x: (&Storage, &Layout),
        scale: (&Storage, &Layout),
        shift: (&Storage, &Layout),
        y: (&mut Storage, &Layout),
        packed_out: &mut Storage,
        scales_out: &mut Storage,
        m: usize,
        k: usize,
        eps: f32,
        kind: u8,
        mod_div: usize,
        _stream: &Stream,
    ) -> Result<()> {
        require_quant_native(x.0, DType::MXFP8, "rms_mod_quant_mxfp8: карта без MXFP8 MMA")?;
        let kind = match kind {
            0 => crate::ops::norm::rms_mod_quant::NormQuantKind::RmsMod,
            1 => crate::ops::norm::rms_mod_quant::NormQuantKind::LnMod,
            2 => crate::ops::norm::rms_mod_quant::NormQuantKind::RmsW { qwen: false },
            3 => crate::ops::norm::rms_mod_quant::NormQuantKind::RmsW { qwen: true },
            other => {
                return Err(SynaptixError::Cuda(format!(
                    "rms_mod_quant_mxfp8: неизвестный kind {other}"
                )))
            }
        };
        let (x_st, x_lo) = x;
        let (s_st, s_lo) = scale;
        let (b_st, b_lo) = shift;
        if !x_lo.is_contiguous() || !s_lo.is_contiguous() || !b_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let dt = x_lo.dtype();
        let x_buf = x_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("rms_mod_quant_mxfp8: x non-cuda"))?;
        let s_buf = s_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("rms_mod_quant_mxfp8: scale non-cuda"))?;
        let b_buf = b_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("rms_mod_quant_mxfp8: shift non-cuda"))?;
        let ord = x_buf.ordinal();
        let ctx = synaptix_core::device::cuda::get(ord)?;
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::ops::norm::rms_mod_quant::RmsModQuantKernels::for_context(&ctx)?;
        let x_off = x_lo.byte_offset();
        let s_off = s_lo.byte_offset();
        let b_off = b_lo.byte_offset();
        let (x_sl, s_sl, b_sl) = (x_buf.slice(), s_buf.slice(), b_buf.slice());
        let y_buf = y
            .0
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("rms_mod_quant_mxfp8: y non-cuda"))?;
        let y_sl = y_buf.slice_mut();
        let p_buf = packed_out
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("rms_mod_quant_mxfp8: packed non-cuda"))?;
        let p_sl = p_buf.slice_mut();
        let sc_buf = scales_out
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("rms_mod_quant_mxfp8: scales non-cuda"))?;
        crate::ops::norm::rms_mod_quant::run_rms_mod_quant_u8(
            &kernels,
            &stream,
            x_sl,
            x_off,
            s_sl,
            s_off,
            b_sl,
            b_off,
            y_sl,
            p_sl,
            sc_buf.slice_mut(),
            m as u32,
            k as u32,
            eps,
            dt,
            kind,
            mod_div as u32,
            true,
        )
    }

    pub(super) fn mxfp8_quantize_act_impl(
        &self,
        x: (&Storage, &Layout),
        packed_out: (&mut Storage, &Layout),
        scales_out: (&mut Storage, &Layout),
        m: usize,
        k: usize,
        _stream: &Stream,
    ) -> Result<()> {
        require_quant_native(x.0, DType::MXFP8, "mxfp8_quantize_act: карта без MXFP8 MMA")?;
        let (x_st, x_lo) = x;
        if !x_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let bf16 = match x_lo.dtype() {
            DType::F16 => false,
            DType::BF16 => true,
            _ => return Err(SynaptixError::Unsupported("mxfp8_quantize_act: x не F16/BF16")),
        };
        let x_buf = x_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("mxfp8_quantize_act: x non-cuda"))?;
        let ord = x_buf.ordinal();
        let ctx = synaptix_core::device::cuda::get(ord)?;
        let stream = synaptix_core::device::cuda::default_stream(ord)?;

        let qk = if bf16 {
            crate::ops::quant::mxfp8::Mxfp8QuantKernels::for_context_bf16(&ctx)?
        } else {
            crate::ops::quant::mxfp8::Mxfp8QuantKernels::for_context(&ctx)?
        };
        let n_el = m * k;
        let x_off = x_lo.byte_offset();
        let x_view = unsafe {
            x_buf
                .slice()
                .slice(x_off..x_off + n_el * 2)
                .transmute::<half::f16>(n_el)
                .ok_or_else(|| SynaptixError::Cuda("mxfp8_quantize_act: transmute x".into()))?
        };
        let p_buf = packed_out
            .0
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("mxfp8_quantize_act: packed non-cuda"))?;
        let s_buf = scales_out
            .0
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("mxfp8_quantize_act: scales non-cuda"))?;
        crate::ops::quant::mxfp8::mxfp8_quant_natural(
            &qk,
            &stream,
            &x_view,
            p_buf.slice_mut(),
            s_buf.slice_mut(),
            m as u32,
            k as u32,
        )
    }

    pub(super) fn mxfp8_dequant_impl(
        &self,
        packed: (&Storage, &Layout),
        scales: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        let (p_st, p_lo) = packed;
        let (s_st, s_lo) = scales;
        let (o_st, o_lo) = out;
        if p_lo.dtype() != DType::MXFP8 {
            return Err(SynaptixError::Unsupported("mxfp8_dequant: packed не MXFP8"));
        }
        let out_bf16 = match o_lo.dtype() {
            DType::F16 => false,
            DType::BF16 => true,
            _ => return Err(SynaptixError::Unsupported("mxfp8_dequant: выход не F16/BF16")),
        };
        if !p_lo.is_contiguous() || !s_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let dims = p_lo.dims();
        let k = *dims.last().ok_or(SynaptixError::Unsupported("mxfp8_dequant: пустая форма"))?;
        if k % 32 != 0 {
            return Err(SynaptixError::Unsupported("mxfp8_dequant: строка не кратна 32"));
        }
        let numel = p_lo.numel();
        let rows = numel / k;
        if s_lo.numel() != rows * (k / 32) {
            return Err(SynaptixError::Unsupported("mxfp8_dequant: форма масштабов"));
        }
        if o_lo.numel() != numel {
            return Err(SynaptixError::Unsupported("mxfp8_dequant: форма выхода"));
        }
        let p_buf = p_st.as_cuda().ok_or(SynaptixError::Unsupported("mxfp8_dequant: packed non-cuda"))?;
        let s_buf = s_st.as_cuda().ok_or(SynaptixError::Unsupported("mxfp8_dequant: scales non-cuda"))?;
        let ctx = p_buf.device().clone();
        let ord = p_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::ops::quant::mxfp8::Mxfp8QuantKernels::for_context(&ctx)?;
        let p_off = p_lo.byte_offset();
        let s_off = s_lo.byte_offset();
        let p_view = p_buf.slice().slice(p_off..p_off + numel);
        let s_view = s_buf.slice().slice(s_off..s_off + rows * (k / 32));
        let o_buf = o_st.as_cuda_mut().ok_or(SynaptixError::Unsupported("mxfp8_dequant: out non-cuda"))?;
        let mut o_view = unsafe { o_buf.slice_mut().transmute_mut::<half::f16>(numel) }
            .ok_or_else(|| SynaptixError::Cuda("mxfp8_dequant: transmute выхода".into()))?;
        crate::ops::quant::mxfp8::mxfp8_dequant_to(
            &kernels,
            &stream,
            &p_view,
            &s_view,
            &mut o_view,
            rows as u32,
            k as u32,
            out_bf16,
        )
    }

    pub(super) fn block_dequant_impl(
        &self,
        packed: &Storage,
        dtype: DType,
        out: (&mut Storage, &Layout),
        n: usize,
        k: usize,
        _stream: &Stream,
    ) -> Result<()> {
        let (out_st, out_lo) = out;
        let (ctx, stream) = ctx_stream_of(packed, "block_dequant")?;
        let src = packed
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("block_dequant: packed не на карте"))?
            .slice();
        let kernels = match out_lo.dtype() {
            DType::F16 => crate::ops::quant::blockq::BlockqDequantKernels::for_context(&ctx)?,
            DType::BF16 => crate::ops::quant::blockq::BlockqDequantKernels::for_context_bf16(&ctx)?,
            _ => return Err(SynaptixError::Unsupported("block_dequant: выход только F16/BF16")),
        };
        let dst = out_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("block_dequant: out не на карте"))?
            .slice_mut();
        crate::ops::quant::blockq::blockq_dequant(&kernels, &stream, dtype, src, dst, n as u32, k as u32)
    }

    pub(super) fn block_gather_dequant_impl(
        &self,
        table: &Storage,
        dtype: DType,
        ids: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        vocab: usize,
        k: usize,
        _stream: &Stream,
    ) -> Result<()> {
        let (ids_st, ids_lo) = ids;
        let (out_st, out_lo) = out;
        if ids_lo.dtype() != DType::U32 {
            return Err(SynaptixError::Unsupported("block_gather_dequant: ids должны быть U32"));
        }
        if !ids_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let (ctx, stream) = ctx_stream_of(table, "block_gather_dequant")?;
        let src = table
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("block_gather_dequant: таблица не на карте"))?
            .slice();
        let kernels = match out_lo.dtype() {
            DType::F16 => crate::ops::quant::blockq::BlockqDequantKernels::for_context(&ctx)?,
            DType::BF16 => crate::ops::quant::blockq::BlockqDequantKernels::for_context_bf16(&ctx)?,
            _ => return Err(SynaptixError::Unsupported("block_gather_dequant: выход только F16/BF16")),
        };
        let n_ids = ids_lo.numel();
        let ids_buf = ids_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("block_gather_dequant: ids не на карте"))?;
        let ids_off = ids_lo.byte_offset();
        let ids_view = unsafe {
            ids_buf
                .slice()
                .slice(ids_off..ids_off + n_ids * 4)
                .transmute::<u32>(n_ids)
                .ok_or_else(|| SynaptixError::Cuda("block_gather_dequant: transmute ids".into()))?
        };
        let dst = out_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("block_gather_dequant: out не на карте"))?
            .slice_mut();
        let mut dst_v = dst.as_view_mut();
        crate::ops::quant::blockq::blockq_gather_dequant(
            &kernels,
            &stream,
            dtype,
            &src.as_view(),
            &ids_view,
            &mut dst_v,
            n_ids as u32,
            vocab as u32,
            k as u32,
        )
    }

    pub(super) fn nvfp4_repack_impl(
        &self,
        packed: &Storage,
        out: &mut Storage,
        n: usize,
        k: usize,
        _stream: &Stream,
    ) -> Result<()> {
        let src = packed
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("nvfp4_repack: вес не на карте"))?;
        let ctx = src.device().clone();
        let ord = src.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::ops::gemm::nvfp4::gemv::Nvfp4MmaGemvShufKernels::for_context(&ctx)?;
        let src_slice = src.slice();
        let dst = out
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("nvfp4_repack: приёмник не на карте"))?;
        let mut dst_slice = dst.slice_mut();
        crate::ops::gemm::nvfp4::gemv::nvfp4_w_repack(
            &kernels,
            &stream,
            &src_slice,
            &mut dst_slice,
            n as u32,
            k as u32,
        )
    }

}
