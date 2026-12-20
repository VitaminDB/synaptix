use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};
use synaptix_core::stream::Stream;
use synaptix_core::tensor::layout::Layout;
use synaptix_core::tensor::storage::Storage;
use super::*;

impl CudaBackend {

    #[allow(clippy::too_many_arguments)]
    pub(super) fn rms_w_scale_quant_mxfp8_impl(
        &self,
        x: (&Storage, &Layout),
        w: (&Storage, &Layout),
        scale: (&Storage, &Layout),
        packed_out: &mut Storage,
        scales_out: &mut Storage,
        m: usize,
        d: usize,
        eps: f32,
        _stream: &Stream,
    ) -> Result<()> {
        for lo in [x.1, w.1, scale.1] {
            if !lo.strides().is_contiguous(lo.shape()) {
                return Err(SynaptixError::NonContiguous);
            }
        }
        let xb = x.0.as_cuda().ok_or(SynaptixError::Unsupported("rms_w_scale_quant_mxfp8: x non-cuda"))?;
        let wb = w.0.as_cuda().ok_or(SynaptixError::Unsupported("rms_w_scale_quant_mxfp8: w non-cuda"))?;
        let sb = scale.0.as_cuda().ok_or(SynaptixError::Unsupported("rms_w_scale_quant_mxfp8: scale non-cuda"))?;
        let ord = xb.ordinal();
        let ctx = synaptix_core::device::cuda::get(ord)?;
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let k = crate::ops::norm::dit_rms::DitRmsKernels::for_context(&ctx)?;
        let pb = packed_out.as_cuda_mut().ok_or(SynaptixError::Unsupported("rms_w_scale_quant_mxfp8: packed non-cuda"))?;
        let scb = scales_out.as_cuda_mut().ok_or(SynaptixError::Unsupported("rms_w_scale_quant_mxfp8: scales non-cuda"))?;
        crate::ops::norm::dit_rms::rms_w_scale_quant_mxfp8(
            &k,
            &stream,
            (xb.slice(), x.1.byte_offset()),
            (wb.slice(), w.1.byte_offset()),
            (sb.slice(), scale.1.byte_offset()),
            pb.slice_mut(),
            scb.slice_mut(),
            m,
            d,
            eps,
            x.1.dtype(),
        )
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(super) fn rms_gate_res_rms_mod_quant_mxfp8_impl(
        &self,
        x: (&Storage, &Layout),
        o: (&Storage, &Layout),
        w_o: (&Storage, &Layout),
        gate_raw: (&Storage, &Layout),
        x_out: &mut Storage,
        next: Option<((&Storage, &Layout), (&Storage, &Layout), &mut Storage, &mut Storage)>,
        m: usize,
        d: usize,
        eps: f32,
        _stream: &Stream,
    ) -> Result<()> {
        for lo in [x.1, o.1, w_o.1, gate_raw.1] {
            if !lo.strides().is_contiguous(lo.shape()) {
                return Err(SynaptixError::NonContiguous);
            }
        }
        let xb = x.0.as_cuda().ok_or(SynaptixError::Unsupported("rms_gate_res: x non-cuda"))?;
        let ob = o.0.as_cuda().ok_or(SynaptixError::Unsupported("rms_gate_res: o non-cuda"))?;
        let wob = w_o.0.as_cuda().ok_or(SynaptixError::Unsupported("rms_gate_res: w_o non-cuda"))?;
        let gb = gate_raw.0.as_cuda().ok_or(SynaptixError::Unsupported("rms_gate_res: gate non-cuda"))?;
        let ord = xb.ordinal();
        let ctx = synaptix_core::device::cuda::get(ord)?;
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let k = crate::ops::norm::dit_rms::DitRmsKernels::for_context(&ctx)?;
        let xob = x_out.as_cuda_mut().ok_or(SynaptixError::Unsupported("rms_gate_res: x_out non-cuda"))?;
        let next_arg = match next {
            Some((wn, sn, pq, sc)) => {
                if !wn.1.strides().is_contiguous(wn.1.shape()) || !sn.1.strides().is_contiguous(sn.1.shape()) {
                    return Err(SynaptixError::NonContiguous);
                }
                let wnb = wn.0.as_cuda().ok_or(SynaptixError::Unsupported("rms_gate_res: w_next non-cuda"))?;
                let snb = sn.0.as_cuda().ok_or(SynaptixError::Unsupported("rms_gate_res: scale_next non-cuda"))?;
                let pqb = pq.as_cuda_mut().ok_or(SynaptixError::Unsupported("rms_gate_res: packed non-cuda"))?;
                let scb = sc.as_cuda_mut().ok_or(SynaptixError::Unsupported("rms_gate_res: scales non-cuda"))?;
                Some(((wnb.slice(), wn.1.byte_offset()), (snb.slice(), sn.1.byte_offset()), pqb.slice_mut(), scb.slice_mut()))
            }
            None => None,
        };
        crate::ops::norm::dit_rms::rms_gate_res_rms_mod_quant_mxfp8(
            &k,
            &stream,
            (xb.slice(), x.1.byte_offset()),
            (ob.slice(), o.1.byte_offset()),
            (wob.slice(), w_o.1.byte_offset()),
            (gb.slice(), gate_raw.1.byte_offset()),
            xob.slice_mut(),
            next_arg,
            m,
            d,
            eps,
            x.1.dtype(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn qkv_qk_norm_rope_inplace_impl(
        &self,
        qkv: (&mut Storage, &Layout),
        norm_q: (&Storage, &Layout),
        norm_k: (&Storage, &Layout),
        cos: (&Storage, &Layout),
        sin: (&Storage, &Layout),
        s: usize,
        h: usize,
        d: usize,
        eps: f32,
        _stream: &Stream,
    ) -> Result<()> {
        for lo in [qkv.1, norm_q.1, norm_k.1, cos.1, sin.1] {
            if !lo.strides().is_contiguous(lo.shape()) {
                return Err(SynaptixError::NonContiguous);
            }
        }
        let nqb = norm_q.0.as_cuda().ok_or(SynaptixError::Unsupported("qkv_qk_norm_rope_inplace: nq non-cuda"))?;
        let nkb = norm_k.0.as_cuda().ok_or(SynaptixError::Unsupported("qkv_qk_norm_rope_inplace: nk non-cuda"))?;
        let cb = cos.0.as_cuda().ok_or(SynaptixError::Unsupported("qkv_qk_norm_rope_inplace: cos non-cuda"))?;
        let sb = sin.0.as_cuda().ok_or(SynaptixError::Unsupported("qkv_qk_norm_rope_inplace: sin non-cuda"))?;
        let ord = nqb.ordinal();
        let ctx = synaptix_core::device::cuda::get(ord)?;
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let k = crate::ops::norm::dit_rms::DitRmsKernels::for_context(&ctx)?;
        let qkvb = qkv.0.as_cuda_mut().ok_or(SynaptixError::Unsupported("qkv_qk_norm_rope_inplace: qkv non-cuda"))?;
        crate::ops::norm::dit_rms::qkv_qk_norm_rope_inplace(
            &k,
            &stream,
            (qkvb.slice_mut(), qkv.1.byte_offset()),
            (nqb.slice(), norm_q.1.byte_offset()),
            (nkb.slice(), norm_k.1.byte_offset()),
            (cb.slice(), cos.1.byte_offset()),
            (sb.slice(), sin.1.byte_offset()),
            s,
            h,
            d,
            eps,
            qkv.1.dtype(),
        )
    }

    pub(super) fn layer_norm_plain_impl(&self, x: (&Storage, &Layout), out: &mut Storage, rows: usize, n: usize, eps: f32, _stream: &Stream) -> Result<()> {
        if !x.1.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let x_buf = x.0.as_cuda().ok_or(SynaptixError::Unsupported("layer_norm_plain: non-cuda"))?;
        let ord = x_buf.ordinal();
        let ctx = synaptix_core::device::cuda::get(ord)?;
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let k = crate::ops::norm::seg_mod::SegModKernels::for_context(&ctx)?;
        let o = out.as_cuda_mut().ok_or(SynaptixError::Unsupported("layer_norm_plain: out"))?;
        crate::ops::norm::seg_mod::layer_norm_plain(&k, &stream, (x_buf.slice(), x.1.byte_offset()), o.slice_mut(), rows, n, eps, x.1.dtype())
    }

    pub(super) fn qk_norm_rope_impl(
        &self,
        x: (&Storage, &Layout),
        w: (&Storage, &Layout),
        cos: (&Storage, &Layout),
        sin: (&Storage, &Layout),
        table_rows: usize,
        out: &mut Storage,
        rows: usize,
        heads: usize,
        d: usize,
        rot_dim: usize,
        pos_off: usize,
        eps: f32,
        interleaved: bool,
        _stream: &Stream,
    ) -> Result<()> {
        for lo in [x.1, w.1, cos.1, sin.1] {
            if !lo.is_contiguous() {
                return Err(SynaptixError::NonContiguous);
            }
        }
        fn buf(st: &Storage) -> Result<&synaptix_core::tensor::storage::CudaBuf> {
            st.as_cuda().ok_or(SynaptixError::Unsupported("qk_norm_rope: non-cuda"))
        }
        let x_buf = buf(x.0)?;
        let ord = x_buf.ordinal();
        let ctx = synaptix_core::device::cuda::get(ord)?;
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let k = crate::ops::norm::seg_mod::SegModKernels::for_context(&ctx)?;
        let (w_buf, c_buf, s_buf) = (buf(w.0)?, buf(cos.0)?, buf(sin.0)?);
        let o_buf = out.as_cuda_mut().ok_or(SynaptixError::Unsupported("qk_norm_rope: out non-cuda"))?;
        crate::ops::norm::seg_mod::qk_norm_rope(
            &k,
            &stream,
            (x_buf.slice(), x.1.byte_offset()),
            (w_buf.slice(), w.1.byte_offset()),
            (c_buf.slice(), cos.1.byte_offset()),
            (s_buf.slice(), sin.1.byte_offset()),
            table_rows,
            o_buf.slice_mut(),
            rows,
            heads,
            d,
            rot_dim,
            pos_off,
            eps,
            interleaved,
            x.1.dtype(),
        )
    }

    pub(super) fn rms_norm_impl(
        &self,
        x: (&Storage, &Layout),
        w: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        eps: f32,
        qwen_gain: bool,
        _stream: &Stream,
    ) -> Result<()> {
        let (x_st, x_lo) = x;
        let (w_st, w_lo) = w;
        let (out_st, _out_lo) = out;
        let dtype = x_lo.dtype();
        if w_lo.dtype() != dtype {
            return Err(SynaptixError::Unsupported(
                "cuda rms_norm: dtype mismatch x/w",
            ));
        }
        let h = *x_lo
            .dims()
            .last()
            .ok_or(SynaptixError::Unsupported("cuda rms_norm: x scalar"))?;
        if w_lo.dims().len() != 1 || w_lo.dims()[0] != h {
            return Err(SynaptixError::Unsupported("cuda rms_norm: weight shape"));
        }
        if !x_lo.is_contiguous() || !w_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let batch = x_lo.numel() / h.max(1);
        let x_buf = x_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda rms_norm: x non-cuda"))?;
        let w_buf = w_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda rms_norm: w non-cuda"))?;
        let out_buf = out_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda rms_norm: out non-cuda"))?;
        let ctx = x_buf.device().clone();
        let ord = x_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::ops::norm::rms::RmsNormKernels::for_context(&ctx)?;
        let variant = if qwen_gain {
            crate::ops::norm::rms::RmsVariant::Qwen
        } else {
            crate::ops::norm::rms::RmsVariant::Plain
        };
        crate::ops::norm::rms::run_rms_norm_u8(
            &kernels,
            &stream,
            x_buf.slice(),
            x_lo.byte_offset(),
            w_buf.slice(),
            w_lo.byte_offset(),
            out_buf.slice_mut(),
            0,
            batch as u32,
            h as u32,
            eps,
            variant,
            dtype,
        )
    }

    pub(super) fn rms_norm_residual_impl(
        &self,
        x: (&Storage, &Layout),
        residual: (&Storage, &Layout),
        w: (&Storage, &Layout),
        hidden_out: (&mut Storage, &Layout),
        y: (&mut Storage, &Layout),
        eps: f32,
        qwen_gain: bool,
        _stream: &Stream,
    ) -> Result<()> {
        let (x_st, x_lo) = x;
        let (r_st, r_lo) = residual;
        let (w_st, w_lo) = w;
        let (h_st, _h_lo) = hidden_out;
        let (y_st, _y_lo) = y;
        let dtype = x_lo.dtype();
        if r_lo.dtype() != dtype || w_lo.dtype() != dtype {
            return Err(SynaptixError::Unsupported(
                "cuda rms_norm_residual: dtype mismatch",
            ));
        }
        let hd = *x_lo
            .dims()
            .last()
            .ok_or(SynaptixError::Unsupported("cuda rms_norm_residual: x scalar"))?;
        if w_lo.dims().len() != 1 || w_lo.dims()[0] != hd {
            return Err(SynaptixError::Unsupported("cuda rms_norm_residual: weight shape"));
        }
        if !x_lo.is_contiguous()
            || !r_lo.is_contiguous()
            || !w_lo.is_contiguous()
            || x_lo.byte_offset() != 0
            || r_lo.byte_offset() != 0
            || w_lo.byte_offset() != 0
        {
            return Err(SynaptixError::NonContiguous);
        }
        let batch = x_lo.numel() / hd.max(1);
        let x_buf = x_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda rms_norm_residual: x non-cuda"))?;
        let r_buf = r_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda rms_norm_residual: r non-cuda"))?;
        let w_buf = w_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda rms_norm_residual: w non-cuda"))?;
        let ctx = x_buf.device().clone();
        let ord = x_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::ops::norm::rms_residual::RmsNormResidualKernels::for_context(&ctx)?;
        let variant = if qwen_gain {
            crate::ops::norm::rms::RmsVariant::Qwen
        } else {
            crate::ops::norm::rms::RmsVariant::Plain
        };
        let h_buf = h_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda rms_norm_residual: hidden_out non-cuda"))?;
        let h_slice = h_buf.slice_mut();

        let y_buf = y_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda rms_norm_residual: y non-cuda"))?;
        crate::ops::norm::rms_residual::run_split_u8(
            &kernels,
            &stream,
            x_buf.slice(),
            r_buf.slice(),
            w_buf.slice(),
            h_slice,
            y_buf.slice_mut(),
            batch as u32,
            hd as u32,
            eps,
            variant,
            dtype,
        )
    }

    pub(super) fn layer_norm_impl(
        &self,
        x: (&Storage, &Layout),
        w: (&Storage, &Layout),
        bias: Option<(&Storage, &Layout)>,
        out: (&mut Storage, &Layout),
        eps: f32,
        _stream: &Stream,
    ) -> Result<()> {
        let (x_st, x_lo) = x;
        let (w_st, w_lo) = w;
        let (out_st, _out_lo) = out;
        let dtype = x_lo.dtype();
        if w_lo.dtype() != dtype {
            return Err(SynaptixError::Unsupported(
                "cuda layer_norm: dtype mismatch x/w",
            ));
        }
        let h = *x_lo
            .dims()
            .last()
            .ok_or(SynaptixError::Unsupported("cuda layer_norm: x scalar"))?;
        if w_lo.dims().len() != 1 || w_lo.dims()[0] != h {
            return Err(SynaptixError::Unsupported("cuda layer_norm: weight shape"));
        }
        if !x_lo.is_contiguous() || !w_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        if let Some((_, b_lo)) = bias {
            if b_lo.dtype() != dtype || b_lo.dims().len() != 1 || b_lo.dims()[0] != h {
                return Err(SynaptixError::Unsupported(
                    "cuda layer_norm: bias shape/dtype",
                ));
            }
            if !b_lo.is_contiguous() {
                return Err(SynaptixError::NonContiguous);
            }
        }
        let batch = x_lo.numel() / h.max(1);
        let x_buf = x_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda layer_norm: x non-cuda"))?;
        let w_buf = w_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda layer_norm: w non-cuda"))?;
        let out_buf = out_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda layer_norm: out non-cuda"))?;
        let ctx = x_buf.device().clone();
        let ord = x_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let beta = match bias {
            Some((b_st, b_lo)) => {
                let b_buf = b_st
                    .as_cuda()
                    .ok_or(SynaptixError::Unsupported("cuda layer_norm: bias non-cuda"))?;
                Some((b_buf.slice(), b_lo.byte_offset()))
            }
            None => None,
        };
        let kernels = crate::ops::norm::layer::LayerNormKernels::for_context(&ctx)?;
        crate::ops::norm::layer::run_u8(
            &kernels,
            &stream,
            x_buf.slice(),
            x_lo.byte_offset(),
            w_buf.slice(),
            w_lo.byte_offset(),
            beta.as_ref().map(|(s, o)| (*s, *o)),
            out_buf.slice_mut(),
            0,
            batch as u32,
            h as u32,
            eps,
            dtype,
        )
    }

    pub(super) fn rope_split_impl(
        &self,
        x: (&Storage, &Layout),
        cos: (&Storage, &Layout),
        sin: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        let (x_st, x_lo) = x;
        let (cos_st, cos_lo) = cos;
        let (sin_st, sin_lo) = sin;
        let (out_st, _out_lo) = out;
        let dtype = x_lo.dtype();
        if cos_lo.dtype() != DType::F32 || sin_lo.dtype() != DType::F32 {
            return Err(SynaptixError::Unsupported(
                "cuda rope_split: cos/sin must be F32",
            ));
        }
        let xr = x_lo.dims().len();
        if xr < 2 {
            return Err(SynaptixError::Unsupported("cuda rope_split: x rank < 2"));
        }
        let d = x_lo.dims()[xr - 1];
        let s_len = x_lo.dims()[xr - 2];
        if cos_lo.dims().len() != 2 || cos_lo.dims()[0] != s_len || cos_lo.dims()[1] * 2 != d {
            return Err(SynaptixError::Unsupported("cuda rope_split: cos shape"));
        }
        if sin_lo.dims() != cos_lo.dims() {
            return Err(SynaptixError::Unsupported("cuda rope_split: sin shape"));
        }
        if !x_lo.is_contiguous() || !cos_lo.is_contiguous() || !sin_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let rows = x_lo.numel() / d.max(1);
        let x_buf = x_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda rope_split: x non-cuda"))?;
        let cos_buf = cos_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda rope_split: cos non-cuda"))?;
        let sin_buf = sin_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda rope_split: sin non-cuda"))?;
        let out_buf = out_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda rope_split: out non-cuda"))?;
        let ctx = x_buf.device().clone();
        let ord = x_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::ops::rope::RopeKernels::for_context(&ctx)?;
        crate::ops::rope::run_rope_split_u8(
            &kernels,
            &stream,
            x_buf.slice(),
            x_lo.byte_offset(),
            out_buf.slice_mut(),
            0,
            cos_buf.slice(),
            cos_lo.byte_offset(),
            sin_buf.slice(),
            sin_lo.byte_offset(),
            rows as u32,
            s_len as u32,
            d as u32,
            dtype,
        )
    }

    pub(super) fn rope_split_partial_impl(
        &self,
        x: (&Storage, &Layout),
        cos: (&Storage, &Layout),
        sin: (&Storage, &Layout),
        rot_dim: usize,
        out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        let (x_st, x_lo) = x;
        let (cos_st, cos_lo) = cos;
        let (sin_st, sin_lo) = sin;
        let (out_st, _out_lo) = out;
        let dtype = x_lo.dtype();
        if cos_lo.dtype() != DType::F32 || sin_lo.dtype() != DType::F32 {
            return Err(SynaptixError::Unsupported(
                "cuda rope_split_partial: cos/sin must be F32",
            ));
        }
        let xr = x_lo.dims().len();
        if xr < 2 {
            return Err(SynaptixError::Unsupported("cuda rope_split_partial: x rank < 2"));
        }
        let d = x_lo.dims()[xr - 1];
        let mut s_len = x_lo.dims()[xr - 2];
        let mut pos_div = 1usize;
        if rot_dim == 0 || rot_dim % 2 != 0 || rot_dim > d {
            return Err(SynaptixError::Unsupported("cuda rope_split_partial: rot_dim"));
        }
        if cos_lo.dims().len() != 2 || cos_lo.dims()[1] * 2 != rot_dim {
            return Err(SynaptixError::Unsupported("cuda rope_split_partial: cos shape"));
        }
        if cos_lo.dims()[0] != s_len {
            if xr >= 3 && cos_lo.dims()[0] == x_lo.dims()[xr - 3] {
                pos_div = s_len;
                s_len = x_lo.dims()[xr - 3];
            } else {
                return Err(SynaptixError::Unsupported("cuda rope_split_partial: cos shape"));
            }
        }
        if sin_lo.dims() != cos_lo.dims() {
            return Err(SynaptixError::Unsupported("cuda rope_split_partial: sin shape"));
        }
        if !x_lo.is_contiguous() || !cos_lo.is_contiguous() || !sin_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let rows = x_lo.numel() / d.max(1);
        let x_buf = x_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda rope_split_partial: x non-cuda"))?;
        let cos_buf = cos_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda rope_split_partial: cos non-cuda"))?;
        let sin_buf = sin_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda rope_split_partial: sin non-cuda"))?;
        let out_buf = out_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda rope_split_partial: out non-cuda"))?;
        let ctx = x_buf.device().clone();
        let ord = x_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::ops::rope::RopeKernels::for_context(&ctx)?;
        crate::ops::rope::run_rope_split_partial_u8(
            &kernels,
            &stream,
            x_buf.slice(),
            x_lo.byte_offset(),
            out_buf.slice_mut(),
            0,
            cos_buf.slice(),
            cos_lo.byte_offset(),
            sin_buf.slice(),
            sin_lo.byte_offset(),
            rows as u32,
            s_len as u32,
            d as u32,
            rot_dim as u32,
            pos_div as u32,
            dtype,
        )
    }

    pub(super) fn rope_interleaved_impl(
        &self,
        x: (&Storage, &Layout),
        cos: (&Storage, &Layout),
        sin: (&Storage, &Layout),
        h: usize,
        out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        let (x_st, x_lo) = x;
        let (cos_st, cos_lo) = cos;
        let (sin_st, sin_lo) = sin;
        let (out_st, _out_lo) = out;
        let dtype = x_lo.dtype();
        if cos_lo.dtype() != DType::F32 || sin_lo.dtype() != DType::F32 {
            return Err(SynaptixError::Unsupported("cuda rope_interleaved: cos/sin must be F32"));
        }

        let xr = x_lo.dims().len();
        if xr != 4 {
            return Err(SynaptixError::Unsupported("cuda rope_interleaved: x rank != 4"));
        }
        let d = x_lo.dims()[3];
        let s_len = x_lo.dims()[1];
        if x_lo.dims()[2] != h {
            return Err(SynaptixError::Unsupported("cuda rope_interleaved: h mismatch"));
        }
        if cos_lo.numel() != s_len * d || sin_lo.numel() != s_len * d {
            return Err(SynaptixError::Unsupported("cuda rope_interleaved: cos/sin numel"));
        }
        if !x_lo.is_contiguous() || !cos_lo.is_contiguous() || !sin_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let rows = x_lo.numel() / d.max(1);
        let x_buf = x_st.as_cuda().ok_or(SynaptixError::Unsupported("cuda rope_interleaved: x non-cuda"))?;
        let cos_buf = cos_st.as_cuda().ok_or(SynaptixError::Unsupported("cuda rope_interleaved: cos non-cuda"))?;
        let sin_buf = sin_st.as_cuda().ok_or(SynaptixError::Unsupported("cuda rope_interleaved: sin non-cuda"))?;
        let out_buf = out_st.as_cuda_mut().ok_or(SynaptixError::Unsupported("cuda rope_interleaved: out non-cuda"))?;
        let ctx = x_buf.device().clone();
        let ord = x_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::ops::rope::RopeKernels::for_context(&ctx)?;
        crate::ops::rope::run_rope_interleaved_u8(
            &kernels, &stream,
            x_buf.slice(), x_lo.byte_offset(),
            out_buf.slice_mut(), 0,
            cos_buf.slice(), cos_lo.byte_offset(),
            sin_buf.slice(), sin_lo.byte_offset(),
            rows as u32, h as u32, s_len as u32, d as u32, dtype,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn group_rms_impl(
        &self,
        x: (&Storage, &Layout),
        w: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        rows: usize,
        groups: usize,
        group: usize,
        eps: f32,
        _stream: &Stream,
    ) -> Result<()> {
        for (lo, what) in [(x.1, "x"), (w.1, "w"), (out.1, "out")] {
            if lo.dtype() != DType::F16 || !lo.strides().is_contiguous(lo.shape()) {
                return Err(SynaptixError::Unsupported("group_rms: только contiguous F16"));
            }
            let _ = what;
        }
        let xb = x.0.as_cuda().ok_or(SynaptixError::Unsupported("group_rms: non-cuda"))?;
        let wb = w.0.as_cuda().ok_or(SynaptixError::Unsupported("group_rms: w non-cuda"))?;
        let ctx = xb.device().clone();
        let stream = synaptix_core::device::cuda::default_stream(xb.ordinal())?;
        let k = crate::models::qwen4::Qwen4DecodeKernels::for_context(&ctx)?;
        let (xo, wo, oo) = (x.1.byte_offset(), w.1.byte_offset(), out.1.byte_offset());
        let ob = out.0.as_cuda_mut().ok_or(SynaptixError::Unsupported("group_rms: out non-cuda"))?;
        crate::models::qwen4::group_rms_f16(
            &k,
            &stream,
            (xb.slice(), xo),
            (wb.slice(), wo),
            (ob.slice_mut(), oo),
            rows as u32,
            groups as u32,
            group as u32,
            eps,
        )
    }

    pub(super) fn rope_apply_dev_impl(
        &self,
        x: (&Storage, &Layout),
        cos: (&Storage, &Layout),
        sin: (&Storage, &Layout),
        start_pos: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        rotary_dim: usize,
        _stream: &Stream,
    ) -> Result<()> {
        let (x_st, x_lo) = x;
        let (cos_st, cos_lo) = cos;
        let (sin_st, sin_lo) = sin;
        let (sp_st, sp_lo) = start_pos;
        let (out_st, _out_lo) = out;
        let dtype = x_lo.dtype();
        if cos_lo.dtype() != dtype || sin_lo.dtype() != dtype {
            return Err(SynaptixError::Unsupported(
                "cuda rope_apply_dev: cos/sin dtype must match x",
            ));
        }
        if sp_lo.dtype() != DType::U32 {
            return Err(SynaptixError::Unsupported(
                "cuda rope_apply_dev: start_pos must be U32",
            ));
        }
        if x_lo.dims().len() != 4 {
            return Err(SynaptixError::Unsupported(
                "cuda rope_apply_dev: x must be rank-4 [b,h,t,hd]",
            ));
        }
        if !x_lo.is_contiguous() || !cos_lo.is_contiguous() || !sin_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let (b, h, t, head_dim) = (
            x_lo.dims()[0],
            x_lo.dims()[1],
            x_lo.dims()[2],
            x_lo.dims()[3],
        );
        let cos_n = cos_lo.numel();
        if sin_lo.numel() != cos_n {
            return Err(SynaptixError::Unsupported(
                "cuda rope_apply_dev: cos/sin numel mismatch",
            ));
        }
        let x_buf = x_st.as_cuda().ok_or(SynaptixError::Unsupported(
            "cuda rope_apply_dev: x non-cuda",
        ))?;
        let cos_buf = cos_st.as_cuda().ok_or(SynaptixError::Unsupported(
            "cuda rope_apply_dev: cos non-cuda",
        ))?;
        let sin_buf = sin_st.as_cuda().ok_or(SynaptixError::Unsupported(
            "cuda rope_apply_dev: sin non-cuda",
        ))?;
        let sp_buf = sp_st.as_cuda().ok_or(SynaptixError::Unsupported(
            "cuda rope_apply_dev: start_pos non-cuda",
        ))?;
        let out_buf = out_st.as_cuda_mut().ok_or(SynaptixError::Unsupported(
            "cuda rope_apply_dev: out non-cuda",
        ))?;
        let ctx = x_buf.device().clone();
        let ord = x_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::ops::rope::RopeKernels::for_context(&ctx)?;

        let sp_off = sp_lo.byte_offset();
        let n_pos = sp_lo.numel().clamp(1, b.max(1));
        let sp_view = unsafe {
            sp_buf
                .slice()
                .slice(sp_off..sp_off + 4 * n_pos)
                .transmute::<u32>(n_pos)
                .ok_or_else(|| SynaptixError::Cuda("rope_apply_dev: transmute start_pos".into()))?
        };
        crate::ops::rope::apply_partial_u8_dev(
            &kernels,
            &stream,
            x_buf.slice(),
            x_lo.byte_offset(),
            out_buf.slice_mut(),
            0,
            cos_buf.slice(),
            cos_lo.byte_offset(),
            sin_buf.slice(),
            sin_lo.byte_offset(),
            cos_n,
            &sp_view,
            b as u32,
            h as u32,
            t as u32,
            head_dim as u32,
            rotary_dim as u32,
            dtype,
        )
    }

    pub(super) fn group_norm_impl(
        &self,
        x: (&Storage, &Layout),
        weight: Option<(&Storage, &Layout)>,
        bias: Option<(&Storage, &Layout)>,
        out: (&mut Storage, &Layout),
        num_groups: usize,
        eps: f32,
        silu: bool,
        nhwc: bool,
        _stream: &Stream,
    ) -> Result<()> {
        let (x_st, x_lo) = x;
        let (out_st, _out_lo) = out;
        let dtype = x_lo.dtype();
        if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Err(SynaptixError::Unsupported("cuda group_norm: dtype"));
        }
        if x_lo.dims().len() < 2 {
            return Err(SynaptixError::Unsupported("cuda group_norm: rank < 2"));
        }
        if !x_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let d = x_lo.dims();
        let b = d[0];

        let (c, hw) = if nhwc {
            (d[d.len() - 1], d[1..d.len() - 1].iter().product::<usize>().max(1))
        } else {
            (d[1], d[2..].iter().product::<usize>().max(1))
        };
        if num_groups == 0 || c % num_groups != 0 {
            return Err(SynaptixError::Unsupported(
                "cuda group_norm: c % num_groups",
            ));
        }

        if weight.is_none() && bias.is_some() {
            return Err(SynaptixError::Unsupported(
                "cuda group_norm: bias без weight",
            ));
        }
        let x_buf = x_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda group_norm: x non-cuda"))?;
        let ctx = x_buf.device().clone();
        let ord = x_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::ops::norm::group::GroupNormKernels::for_context(&ctx)?;
        let affine = match (weight, bias) {
            (Some((w_st, w_lo)), Some((b_st, b_lo))) => {
                if w_lo.dtype() != dtype || b_lo.dtype() != dtype {
                    return Err(SynaptixError::Unsupported("cuda group_norm: affine dtype"));
                }
                if !w_lo.is_contiguous() || !b_lo.is_contiguous() {
                    return Err(SynaptixError::NonContiguous);
                }
                let w_buf = w_st
                    .as_cuda()
                    .ok_or(SynaptixError::Unsupported("cuda group_norm: w non-cuda"))?;
                let b_buf = b_st
                    .as_cuda()
                    .ok_or(SynaptixError::Unsupported("cuda group_norm: b non-cuda"))?;
                Some((
                    w_buf.slice(),
                    w_lo.byte_offset(),
                    b_buf.slice(),
                    b_lo.byte_offset(),
                ))
            }
            (Some(_), None) => {
                return Err(SynaptixError::Unsupported(
                    "cuda group_norm: weight без bias",
                ))
            }
            _ => None,
        };
        let x_slice = x_buf.slice();
        let x_off = x_lo.byte_offset();
        let out_buf = out_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda group_norm: out non-cuda"))?;
        crate::ops::norm::group::run_u8(
            &kernels,
            &stream,
            x_slice,
            x_off,
            affine,
            out_buf.slice_mut(),
            0,
            b as u32,
            c as u32,
            hw as u32,
            num_groups as u32,
            eps,
            silu,
            nhwc,
            dtype,
        )
    }

    pub(super) fn pixel_norm_impl(
        &self,
        x: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        c: usize,
        eps: f32,
        silu: bool,
        _stream: &Stream,
    ) -> Result<()> {
        let (x_st, x_lo) = x;
        let (out_st, _out_lo) = out;
        let dtype = x_lo.dtype();
        if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Err(SynaptixError::Unsupported("cuda pixel_norm: dtype"));
        }
        if !x_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let d = x_lo.dims();
        if d.len() < 2 || d[1] != c {
            return Err(SynaptixError::Unsupported("cuda pixel_norm: shape"));
        }
        let b = d[0];
        let s = d[2..].iter().product::<usize>().max(1);
        let x_buf = x_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda pixel_norm: x non-cuda"))?;
        let ctx = x_buf.device().clone();
        let ord = x_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::ops::norm::pixel::PixelNormKernels::for_context(&ctx)?;
        let x_slice = x_buf.slice();
        let x_off = x_lo.byte_offset();
        let out_buf = out_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda pixel_norm: out non-cuda"))?;
        crate::ops::norm::pixel::run_u8(
            &kernels,
            &stream,
            x_slice,
            x_off,
            out_buf.slice_mut(),
            0,
            b as u32,
            c as u32,
            s as u64,
            eps,
            silu,
            dtype,
        )
    }

}
