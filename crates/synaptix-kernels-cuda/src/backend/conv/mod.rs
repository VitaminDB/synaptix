use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};
use synaptix_core::stream::Stream;
use synaptix_core::tensor::layout::Layout;
use synaptix_core::tensor::storage::Storage;
use super::*;

impl CudaBackend {

    pub(super) fn conv2d_impl(
        &self,
        input: (&Storage, &Layout),
        weight: (&Storage, &Layout),
        bias: Option<(&Storage, &Layout)>,
        out: (&mut Storage, &Layout),
        stride: (usize, usize),
        padding: (usize, usize),
        _stream: &Stream,
    ) -> Result<()> {
        let (in_st, in_lo) = input;
        let (w_st, w_lo) = weight;
        let (out_st, _out_lo) = out;
        let dtype = in_lo.dtype();
        if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Err(SynaptixError::Unsupported("cuda conv2d: dtype"));
        }
        if w_lo.dtype() != dtype {
            return Err(SynaptixError::Unsupported(
                "cuda conv2d: dtype mismatch x/w",
            ));
        }
        if in_lo.dims().len() != 4 || w_lo.dims().len() != 4 {
            return Err(SynaptixError::Unsupported("cuda conv2d: rank != 4"));
        }
        if !in_lo.is_contiguous() || !w_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let d = in_lo.dims();
        let (b, c_in, h, w) = (d[0], d[1], d[2], d[3]);
        let wd = w_lo.dims();
        let (c_out, kh, kw) = (wd[0], wd[2], wd[3]);
        if wd[1] != c_in {
            return Err(SynaptixError::Unsupported("cuda conv2d: c_in mismatch"));
        }
        if let Some((_, b_lo)) = bias {
            if b_lo.dtype() != dtype || b_lo.dims().len() != 1 || b_lo.dims()[0] != c_out {
                return Err(SynaptixError::Unsupported("cuda conv2d: bias shape/dtype"));
            }
            if !b_lo.is_contiguous() {
                return Err(SynaptixError::NonContiguous);
            }
        }
        let in_buf = in_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda conv2d: in non-cuda"))?;
        let w_buf = w_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda conv2d: w non-cuda"))?;
        let ctx = in_buf.device().clone();
        let ord = in_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::ops::conv::d2::conv2d::Conv2dKernels::for_context(&ctx)?;
        let bias_arg = match bias {
            Some((b_st, b_lo)) => {
                let b_buf = b_st
                    .as_cuda()
                    .ok_or(SynaptixError::Unsupported("cuda conv2d: bias non-cuda"))?;
                Some((b_buf.slice(), b_lo.byte_offset()))
            }
            None => None,
        };
        let in_slice = in_buf.slice();
        let in_off = in_lo.byte_offset();
        let w_slice = w_buf.slice();
        let w_off = w_lo.byte_offset();
        let out_buf = out_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda conv2d: out non-cuda"))?;
        crate::ops::conv::d2::conv2d::run_conv2d_u8(
            &kernels,
            &stream,
            in_slice,
            in_off,
            w_slice,
            w_off,
            bias_arg,
            out_buf.slice_mut(),
            0,
            b as u32,
            c_in as u32,
            h as u32,
            w as u32,
            c_out as u32,
            kh as u32,
            kw as u32,
            stride.0 as u32,
            stride.1 as u32,
            padding.0 as u32,
            padding.1 as u32,
            dtype,
        )
    }

    pub(super) fn conv3d_impl(
        &self,
        input: (&Storage, &Layout),
        weight: (&Storage, &Layout),
        bias: Option<(&Storage, &Layout)>,
        out: (&mut Storage, &Layout),
        stride: (usize, usize, usize),
        padding: (usize, usize, usize),
        _stream: &Stream,
    ) -> Result<()> {
        let (in_st, in_lo) = input;
        let (w_st, w_lo) = weight;
        let (out_st, _out_lo) = out;
        let dtype = in_lo.dtype();
        if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Err(SynaptixError::Unsupported("cuda conv3d: dtype"));
        }
        if w_lo.dtype() != dtype {
            return Err(SynaptixError::Unsupported("cuda conv3d: dtype mismatch x/w"));
        }
        if in_lo.dims().len() != 5 || w_lo.dims().len() != 5 {
            return Err(SynaptixError::Unsupported("cuda conv3d: rank != 5"));
        }
        if !in_lo.is_contiguous() || !w_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let d = in_lo.dims();
        let (b, c_in, dz, h, w) = (d[0], d[1], d[2], d[3], d[4]);
        let wd = w_lo.dims();
        let (c_out, kd, kh, kw) = (wd[0], wd[2], wd[3], wd[4]);
        if wd[1] != c_in {
            return Err(SynaptixError::Unsupported("cuda conv3d: c_in mismatch"));
        }
        if let Some((_, b_lo)) = bias {
            if b_lo.dtype() != dtype || b_lo.dims().len() != 1 || b_lo.dims()[0] != c_out {
                return Err(SynaptixError::Unsupported("cuda conv3d: bias shape/dtype"));
            }
            if !b_lo.is_contiguous() {
                return Err(SynaptixError::NonContiguous);
            }
        }
        let in_buf = in_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda conv3d: in non-cuda"))?;
        let w_buf = w_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda conv3d: w non-cuda"))?;
        let ctx = in_buf.device().clone();
        let ord = in_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::ops::conv::d3::conv3d::Conv3dKernels::for_context(&ctx)?;
        let bias_arg = match bias {
            Some((b_st, b_lo)) => {
                let b_buf = b_st
                    .as_cuda()
                    .ok_or(SynaptixError::Unsupported("cuda conv3d: bias non-cuda"))?;
                Some((b_buf.slice(), b_lo.byte_offset()))
            }
            None => None,
        };
        let in_slice = in_buf.slice();
        let in_off = in_lo.byte_offset();
        let w_slice = w_buf.slice();
        let w_off = w_lo.byte_offset();
        let out_buf = out_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda conv3d: out non-cuda"))?;
        crate::ops::conv::d3::conv3d::run_conv3d_u8(
            &kernels,
            &stream,
            in_slice,
            in_off,
            w_slice,
            w_off,
            bias_arg,
            out_buf.slice_mut(),
            0,
            b as u32,
            c_in as u32,
            dz as u32,
            h as u32,
            w as u32,
            c_out as u32,
            kd as u32,
            kh as u32,
            kw as u32,
            stride.0 as u32,
            stride.1 as u32,
            stride.2 as u32,
            padding.0 as u32,
            padding.1 as u32,
            padding.2 as u32,
            dtype,
        )
    }

    pub(super) fn im2col_impl(
        &self,
        input: (&Storage, &Layout),
        col: (&mut Storage, &Layout),
        kh: usize,
        kw: usize,
        h_out: usize,
        w_out: usize,
        stride: (usize, usize),
        padding: (usize, usize),
        m_offset: u64,
        m_count: u64,
        _stream: &Stream,
    ) -> Result<()> {
        let (in_st, in_lo) = input;
        let (col_st, _col_lo) = col;
        let dtype = in_lo.dtype();
        if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Err(SynaptixError::Unsupported("cuda im2col: dtype"));
        }
        if in_lo.dims().len() != 4 {
            return Err(SynaptixError::Unsupported("cuda im2col: rank != 4"));
        }
        if !in_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let d = in_lo.dims();
        let (b, c_in, h, w) = (d[0], d[1], d[2], d[3]);
        let in_buf = in_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda im2col: in non-cuda"))?;
        let ctx = in_buf.device().clone();
        let ord = in_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::ops::conv::d2::im2col::Im2colKernels::for_context(&ctx)?;
        let in_slice = in_buf.slice();
        let in_off = in_lo.byte_offset();
        let col_buf = col_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda im2col: col non-cuda"))?;
        crate::ops::conv::d2::im2col::run_im2col_u8(
            &kernels,
            &stream,
            in_slice,
            in_off,
            col_buf.slice_mut(),
            0,
            b as u32,
            c_in as u32,
            h as u32,
            w as u32,
            kh as u32,
            kw as u32,
            h_out as u32,
            w_out as u32,
            stride.0 as u32,
            stride.1 as u32,
            padding.0 as u32,
            padding.1 as u32,
            m_offset,
            m_count,
            dtype,
        )
    }

    pub(super) fn nchw_to_nhwc_impl(
        &self,
        src: (&Storage, &Layout),
        dst: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        let (s_st, s_lo) = src;
        let (d_st, _d_lo) = dst;
        let dtype = s_lo.dtype();
        if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Err(SynaptixError::Unsupported("cuda nchw_to_nhwc: dtype"));
        }
        if s_lo.dims().len() != 4 || !s_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let d = s_lo.dims();
        let (b, c, h, w) = (d[0], d[1], d[2], d[3]);
        let s_buf = s_st.as_cuda().ok_or(SynaptixError::Unsupported(
            "cuda nchw_to_nhwc: src non-cuda",
        ))?;
        let ctx = s_buf.device().clone();
        let ord = s_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::ops::conv::layout::nchw_nhwc::NchwNhwcKernels::for_context(&ctx)?;
        let s_slice = s_buf.slice();
        let s_off = s_lo.byte_offset();
        let d_buf = d_st.as_cuda_mut().ok_or(SynaptixError::Unsupported(
            "cuda nchw_to_nhwc: dst non-cuda",
        ))?;
        crate::ops::conv::layout::nchw_nhwc::run_nchw_to_nhwc_u8(
            &kernels,
            &stream,
            s_slice,
            s_off,
            d_buf.slice_mut(),
            0,
            b as u32,
            c as u32,
            h as u32,
            w as u32,
            dtype,
        )
    }

    pub(super) fn nhwc_to_nchw_impl(
        &self,
        src: (&Storage, &Layout),
        dst: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        let (s_st, s_lo) = src;
        let (d_st, d_lo) = dst;
        let dtype = s_lo.dtype();
        if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Err(SynaptixError::Unsupported("cuda nhwc_to_nchw: dtype"));
        }
        if s_lo.dims().len() != 4 || !s_lo.strides().is_contiguous(s_lo.shape()) {
            return Err(SynaptixError::NonContiguous);
        }

        let d = d_lo.dims();
        let (b, c, h, w) = (d[0], d[1], d[2], d[3]);
        let s_buf = s_st.as_cuda().ok_or(SynaptixError::Unsupported(
            "cuda nhwc_to_nchw: src non-cuda",
        ))?;
        let ctx = s_buf.device().clone();
        let ord = s_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::ops::conv::layout::nchw_nhwc::NchwNhwcKernels::for_context(&ctx)?;
        let s_slice = s_buf.slice();
        let s_off = s_lo.byte_offset();
        let d_buf = d_st.as_cuda_mut().ok_or(SynaptixError::Unsupported(
            "cuda nhwc_to_nchw: dst non-cuda",
        ))?;
        crate::ops::conv::layout::nchw_nhwc::run_nhwc_to_nchw_u8(
            &kernels,
            &stream,
            s_slice,
            s_off,
            d_buf.slice_mut(),
            0,
            b as u32,
            c as u32,
            h as u32,
            w as u32,
            dtype,
        )
    }

    pub(super) fn conv2d_implicit_nhwc_impl(
        &self,
        input_nhwc: (&Storage, &Layout),
        filter_krsc: (&Storage, &Layout),
        bias: Option<(&Storage, &Layout)>,
        residual: Option<(&Storage, &Layout)>,
        temb: Option<(&Storage, &Layout)>,
        out: (&mut Storage, &Layout),
        out_nhwc: bool,
        stride: (usize, usize),
        padding: (usize, usize),
        _stream: &Stream,
    ) -> Result<()> {
        let (in_st, in_lo) = input_nhwc;
        let (f_st, f_lo) = filter_krsc;
        let (out_st, out_lo) = out;
        let dtype = in_lo.dtype();
        if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Err(SynaptixError::Unsupported("conv2d_implicit: dtype F32/F16/BF16"));
        }
        if f_lo.dtype() != dtype {
            return Err(SynaptixError::Unsupported("conv2d_implicit: filter dtype"));
        }
        if in_lo.dims().len() != 4 || f_lo.dims().len() != 4 || out_lo.dims().len() != 4 {
            return Err(SynaptixError::Unsupported("conv2d_implicit: rank != 4"));
        }

        if !in_lo.strides().is_contiguous(in_lo.shape()) || !f_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let d = in_lo.dims();
        let (n, h, w, c) = (d[0], d[1], d[2], d[3]);
        let fd = f_lo.dims();
        let (k, r, s, c_chk) = (fd[0], fd[1], fd[2], fd[3]);
        if c_chk != c {
            return Err(SynaptixError::Unsupported("conv2d_implicit: C mismatch"));
        }
        let od = out_lo.dims();
        let (p, q) = if out_nhwc {
            if od[0] != n || od[3] != k {
                return Err(SynaptixError::Unsupported("conv2d_implicit: out shape nhwc"));
            }
            (od[1], od[2])
        } else {
            if od[0] != n || od[1] != k {
                return Err(SynaptixError::Unsupported("conv2d_implicit: out shape"));
            }
            (od[2], od[3])
        };
        let in_buf = in_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("conv2d_implicit: in non-cuda"))?;
        let f_buf = f_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("conv2d_implicit: f non-cuda"))?;
        let bias_buf = match bias {
            Some((st, lo)) => {
                if lo.dtype() != dtype || !lo.is_contiguous() || lo.numel() != k {
                    return Err(SynaptixError::Unsupported("conv2d_implicit: bias shape"));
                }
                Some(st.as_cuda().ok_or(SynaptixError::Unsupported("conv2d_implicit: bias non-cuda"))?)
            }
            None => None,
        };
        let res_buf = match residual {
            Some((st, lo)) => {
                if lo.dtype() != dtype || !lo.is_contiguous() || lo.numel() != n * k * p * q || lo.offset() != 0 {
                    return Err(SynaptixError::Unsupported("conv2d_implicit: residual shape"));
                }
                Some(st.as_cuda().ok_or(SynaptixError::Unsupported("conv2d_implicit: residual non-cuda"))?)
            }
            None => None,
        };
        let temb_buf = match temb {
            Some((st, lo)) => {
                if lo.dtype() != dtype || !lo.is_contiguous() || lo.numel() != n * k {
                    return Err(SynaptixError::Unsupported("conv2d_implicit: temb shape"));
                }
                Some(st.as_cuda().ok_or(SynaptixError::Unsupported("conv2d_implicit: temb non-cuda"))?)
            }
            None => None,
        };
        let ctx = in_buf.device().clone();
        let ord = in_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let in_slice = in_buf.slice();
        let in_off = in_lo.byte_offset();
        let f_slice = f_buf.slice();
        let f_off = f_lo.byte_offset();
        let bias_s = bias_buf.map(|b| b.slice());
        let res_s = res_buf.map(|b| b.slice());
        let temb_s = temb_buf.map(|b| b.slice());
        let out_buf = out_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("conv2d_implicit: out non-cuda"))?;
        if dtype == DType::F32 {
            let kernels = crate::ops::conv::d2::implicit::f32::ImplicitConvF32Kernels::for_context(&ctx)?;
            return crate::ops::conv::d2::implicit::f32::run_conv2d_implicit_nhwc_f32_u8(
                &kernels,
                &stream,
                in_slice,
                in_off,
                f_slice,
                f_off,
                out_buf.slice_mut(),
                0,
                n as u32,
                h as u32,
                w as u32,
                c as u32,
                k as u32,
                r as u32,
                s as u32,
                p as u32,
                q as u32,
                padding.0 as u32,
                padding.1 as u32,
                stride.0 as u32,
                stride.1 as u32,
                bias_s,
                res_s,
                temb_s,
                out_nhwc,
            );
        }
        let kernels = crate::ops::conv::d2::implicit::ImplicitConvKernels::for_context(&ctx)?;
        crate::ops::conv::d2::implicit::run_conv2d_implicit_nhwc_u8(
            &kernels,
            &stream,
            in_slice,
            in_off,
            f_slice,
            f_off,
            out_buf.slice_mut(),
            0,
            n as u32,
            h as u32,
            w as u32,
            c as u32,
            k as u32,
            r as u32,
            s as u32,
            p as u32,
            q as u32,
            padding.0 as u32,
            padding.1 as u32,
            stride.0 as u32,
            stride.1 as u32,
            bias_s,
            res_s,
            temb_s,
            out_nhwc,
            dtype,
        )
    }

    pub(super) fn conv_epilogue_impl(
        &self,
        out2d: (&Storage, &Layout),
        bias: Option<(&Storage, &Layout)>,
        residual: Option<(&Storage, &Layout)>,
        temb_bc: Option<(&Storage, &Layout)>,
        out: (&mut Storage, &Layout),
        b: usize,
        c: usize,
        h: usize,
        w: usize,
        _stream: &Stream,
    ) -> Result<()> {
        let (in_st, in_lo) = out2d;
        let (out_st, _out_lo) = out;
        let dtype = in_lo.dtype();
        if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Err(SynaptixError::Unsupported("cuda conv_epilogue: dtype"));
        }
        if !in_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        if let Some((_, b_lo)) = bias {
            if b_lo.dtype() != dtype || b_lo.dims().len() != 1 || b_lo.dims()[0] != c {
                return Err(SynaptixError::Unsupported(
                    "cuda conv_epilogue: bias shape/dtype",
                ));
            }
            if !b_lo.is_contiguous() {
                return Err(SynaptixError::NonContiguous);
            }
        }
        if let Some((_, r_lo)) = residual {
            if r_lo.dtype() != dtype || r_lo.dims().len() != 4 || r_lo.dims() != [b, c, h, w] {
                return Err(SynaptixError::Unsupported(
                    "cuda conv_epilogue: residual shape/dtype",
                ));
            }
            if !r_lo.is_contiguous() {
                return Err(SynaptixError::NonContiguous);
            }
        }
        if let Some((_, t_lo)) = temb_bc {
            if t_lo.dtype() != dtype || t_lo.dims().len() != 2 || t_lo.dims() != [b, c] {
                return Err(SynaptixError::Unsupported(
                    "cuda conv_epilogue: temb shape/dtype",
                ));
            }
            if !t_lo.is_contiguous() {
                return Err(SynaptixError::NonContiguous);
            }
        }
        let in_buf = in_st.as_cuda().ok_or(SynaptixError::Unsupported(
            "cuda conv_epilogue: in non-cuda",
        ))?;
        let ctx = in_buf.device().clone();
        let ord = in_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::ops::conv::d2::epilogue::ConvEpilogueKernels::for_context(&ctx)?;
        let bias_arg = match bias {
            Some((b_st, b_lo)) => {
                let b_buf = b_st.as_cuda().ok_or(SynaptixError::Unsupported(
                    "cuda conv_epilogue: bias non-cuda",
                ))?;
                Some((b_buf.slice(), b_lo.byte_offset()))
            }
            None => None,
        };
        let res_arg = match residual {
            Some((r_st, r_lo)) => {
                let r_buf = r_st.as_cuda().ok_or(SynaptixError::Unsupported(
                    "cuda conv_epilogue: residual non-cuda",
                ))?;
                Some((r_buf.slice(), r_lo.byte_offset()))
            }
            None => None,
        };
        let temb_arg = match temb_bc {
            Some((t_st, t_lo)) => {
                let t_buf = t_st.as_cuda().ok_or(SynaptixError::Unsupported(
                    "cuda conv_epilogue: temb non-cuda",
                ))?;
                Some((t_buf.slice(), t_lo.byte_offset()))
            }
            None => None,
        };
        let in_slice = in_buf.slice();
        let in_off = in_lo.byte_offset();
        let out_buf = out_st.as_cuda_mut().ok_or(SynaptixError::Unsupported(
            "cuda conv_epilogue: out non-cuda",
        ))?;
        crate::ops::conv::d2::epilogue::run_conv_epilogue_u8(
            &kernels,
            &stream,
            in_slice,
            in_off,
            bias_arg,
            res_arg,
            temb_arg,
            out_buf.slice_mut(),
            0,
            b as u32,
            c as u32,
            h as u32,
            w as u32,
            dtype,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dflash_block_conv_impl(
        &self,
        x: (&Storage, &Layout),
        delta: (&Storage, &Layout),
        base: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        bs: usize,
        h: usize,
        taps: usize,
        groups: usize,
        group: usize,
        side: usize,
        _stream: &Stream,
    ) -> Result<()> {
        let (x_st, x_lo) = x;
        let (d_st, d_lo) = delta;
        let (b_st, b_lo) = base;
        let (o_st, o_lo) = out;
        let dtype = x_lo.dtype();
        if !matches!(dtype, DType::BF16 | DType::F16 | DType::F32) {
            return Err(SynaptixError::Unsupported("cuda dflash_block_conv: dtype"));
        }
        if d_lo.dtype() != dtype || b_lo.dtype() != dtype || o_lo.dtype() != dtype {
            return Err(SynaptixError::Unsupported("cuda dflash_block_conv: dtype mismatch"));
        }
        if !x_lo.is_contiguous() || !d_lo.is_contiguous() || !b_lo.is_contiguous() || !o_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let x_buf = x_st.as_cuda().ok_or(SynaptixError::Unsupported("cuda dflash_block_conv: x non-cuda"))?;
        let d_buf = d_st.as_cuda().ok_or(SynaptixError::Unsupported("cuda dflash_block_conv: delta non-cuda"))?;
        let b_buf = b_st.as_cuda().ok_or(SynaptixError::Unsupported("cuda dflash_block_conv: base non-cuda"))?;
        let ctx = x_buf.device().clone();
        let ord = x_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::ops::conv::block_conv::BlockConvKernels::for_context(&ctx)?;
        let o_buf = o_st.as_cuda_mut().ok_or(SynaptixError::Unsupported("cuda dflash_block_conv: out non-cuda"))?;
        crate::ops::conv::block_conv::run_dflash_block_conv_u8(
            &kernels,
            &stream,
            x_buf.slice(),
            x_lo.byte_offset(),
            d_buf.slice(),
            d_lo.byte_offset(),
            b_buf.slice(),
            b_lo.byte_offset(),
            o_buf.slice_mut(),
            o_lo.byte_offset(),
            bs,
            h,
            taps,
            groups,
            group,
            side,
            dtype,
        )
    }

}
