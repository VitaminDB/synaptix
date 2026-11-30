use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};
use synaptix_core::stream::Stream;
use synaptix_core::tensor::layout::Layout;
use synaptix_core::tensor::storage::Storage;
use super::*;

impl CudaBackend {

    pub(super) fn flash_attention_impl(
        &self,
        q: (&Storage, &Layout),
        k: (&Storage, &Layout),
        v: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        scale: f32,
        causal: bool,
        _stream: &Stream,
    ) -> Result<()> {
        let (q_st, q_lo) = q;
        let (k_st, k_lo) = k;
        let (v_st, v_lo) = v;
        let (out_st, _out_lo) = out;
        let dtype = q_lo.dtype();
        if k_lo.dtype() != dtype || v_lo.dtype() != dtype {
            return Err(SynaptixError::Unsupported(
                "cuda flash: dtype mismatch q/k/v",
            ));
        }
        if q_lo.dims().len() != 4 || k_lo.dims().len() != 4 || v_lo.dims().len() != 4 {
            return Err(SynaptixError::Unsupported(
                "cuda flash: expect rank-4 [B,H,T,D]",
            ));
        }
        let b = q_lo.dims()[0];
        let nh = q_lo.dims()[1];
        let t_q = q_lo.dims()[2];
        let d = q_lo.dims()[3];
        let nkv = k_lo.dims()[1];
        let t_kv = k_lo.dims()[2];
        if k_lo.dims()[0] != b || k_lo.dims()[3] != d || v_lo.dims() != k_lo.dims() {
            return Err(SynaptixError::Unsupported("cuda flash: k/v shape"));
        }
        if nkv == 0 || nh % nkv != 0 || d == 0 || d > 1024 {
            return Err(SynaptixError::Unsupported("cuda flash: GQA/D constraints"));
        }
        if !q_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }

        let derive_tstride = |lo: &Layout| -> Option<u32> {
            let s = lo.strides().as_slice();
            let dd = lo.dims();
            let hd_i = dd[3] as isize;
            let nkv_i = dd[1] as isize;
            if hd_i > 0
                && s[3] == 1
                && s[2] == hd_i
                && s[1] > 0
                && s[1] % hd_i == 0
                && s[0] == nkv_i * s[1]
            {
                Some((s[1] / hd_i) as u32)
            } else {
                None
            }
        };
        let t_stride_k = derive_tstride(k_lo).ok_or(SynaptixError::NonContiguous)?;
        let t_stride_v = derive_tstride(v_lo).ok_or(SynaptixError::NonContiguous)?;
        if t_stride_k != t_stride_v {
            return Err(SynaptixError::Unsupported(
                "cuda flash: k/v t_stride mismatch",
            ));
        }
        let t_stride = t_stride_k;

        let ctx = q_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda flash: q non-cuda"))?
            .device()
            .clone();
        let ord = q_st.as_cuda().ok_or(SynaptixError::Unsupported("cuda: вход не на CUDA"))?.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;

        let q_buf = q_st.as_cuda().ok_or(SynaptixError::Unsupported("cuda: вход не на CUDA"))?;
        let k_buf = k_st.as_cuda().ok_or(SynaptixError::Unsupported("cuda: вход не на CUDA"))?;
        let v_buf = v_st.as_cuda().ok_or(SynaptixError::Unsupported("cuda: вход не на CUDA"))?;
        let out_buf = out_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda flash: out non-cuda"))?;

        if t_stride as usize == t_kv
            && q_lo.offset() == 0
            && k_lo.offset() == 0
            && v_lo.offset() == 0
            && fp8_attention_applies(dtype, d, causal, nh, nkv, t_q, t_kv)
        {
            let k8 = crate::ops::attention::prefill::fp8::FlashFp8Kernels::for_dtype(&ctx, dtype)?;
            return crate::ops::attention::prefill::fp8::flash_fp8_bshd(
                &k8, &stream, (q_buf.slice(), 0), (k_buf.slice(), 0), (v_buf.slice(), 0), out_buf.slice_mut(), b * nh, 1, t_q, t_kv, scale, true,
            );
        }

        use synaptix_core::backend::attn::{mode, AttnMode};
        enum Choice {
            Fa4,
            Fa2,
            Decode,
        }
        let fa4_ok =
            (dtype == DType::BF16 || dtype == DType::F16) && (d == 64 || d == 128 || d == 256);
        let fa2_ok = dtype == DType::BF16 && (d == 128 || d == 256);
        let choice = match mode() {
            AttnMode::Auto => {
                if t_q > 1 && fa4_ok {
                    Choice::Fa4
                } else {
                    Choice::Decode
                }
            }
            AttnMode::Fa4 => {
                if fa4_ok {
                    Choice::Fa4
                } else {
                    Choice::Decode
                }
            }
            AttnMode::Fa2 => {
                if fa2_ok {
                    Choice::Fa2
                } else {
                    Choice::Decode
                }
            }
            AttnMode::FlashDecode => Choice::Decode,
        };
        if let Choice::Fa4 = choice {

            let kernels = crate::ops::attention::prefill::splitq::FlashSplitQKernels::for_context(&ctx)?;
            return crate::ops::attention::prefill::splitq::flash_splitq_u8(
                &kernels,
                &stream,
                q_buf.slice(),
                q_lo.byte_offset(),
                k_buf.slice(),
                k_lo.byte_offset(),
                v_buf.slice(),
                v_lo.byte_offset(),
                out_buf.slice_mut(),
                0,
                b as u32,
                nh as u32,
                nkv as u32,
                t_q as u32,
                t_kv as u32,
                d as u32,
                scale,
                causal,
                t_stride,
                dtype,
                false,
            );
        } else if let Choice::Fa2 = choice {
            let kernels = crate::ops::attention::prefill::bf16::FlashAttnBf16Kernels::for_context(&ctx)?;
            let n_rep = (nh / nkv) as u32;
            let q_pos_base = (t_kv - t_q) as u32;

            kernels.flash_attn2_fwd_u8(
                &stream,
                q_buf.slice(),
                q_lo.byte_offset(),
                k_buf.slice(),
                k_lo.byte_offset(),
                v_buf.slice(),
                v_lo.byte_offset(),
                out_buf.slice_mut(),
                0,
                scale,
                b as u32,
                nh as u32,
                nkv as u32,
                t_q as u32,
                t_kv as u32,
                d as u32,
                n_rep,
                q_pos_base,
                if causal { 1 } else { 0 },
                t_stride,
            )
        } else {

            let rows = (b * nh * t_q) as u32;
            let split_k = if t_q == 1 {
                let occ = (128 / rows.max(1)).max(1);
                let long = (t_kv as u32).div_ceil(2048);
                occ.max(long).clamp(1, 32)
            } else {
                1
            };
            let kernels = crate::ops::attention::decode::dense::FlashDecodeKernels::for_context(&ctx)?;
            crate::ops::attention::decode::dense::flash_decode_u8(
                &kernels,
                &stream,
                q_buf.slice(),
                q_lo.byte_offset(),
                k_buf.slice(),
                k_lo.byte_offset(),
                v_buf.slice(),
                v_lo.byte_offset(),
                out_buf.slice_mut(),
                0,
                b as u32,
                nh as u32,
                nkv as u32,
                t_q as u32,
                t_kv as u32,
                d as u32,
                scale,
                causal,
                split_k,
                t_stride,
                dtype,
            )
        }
    }

    pub(super) fn flash_attention_blocks_impl(
        &self,
        q: (&Storage, &Layout),
        k: (&Storage, &Layout),
        v: (&Storage, &Layout),
        table: (&Storage, &Layout),
        tail_from: (&Storage, &Layout),
        tail_len: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        ratio: usize,
        scale: f32,
        row_offset: usize,
        _stream: &Stream,
    ) -> Result<()> {
        let (q_st, q_lo) = q;
        let (k_st, k_lo) = k;
        let (v_st, v_lo) = v;
        let (tb_st, tb_lo) = table;
        let (tf_st, _tf_lo) = tail_from;
        let (tl_st, _tl_lo) = tail_len;
        let (out_st, _out_lo) = out;
        let dtype = q_lo.dtype();
        if k_lo.dtype() != dtype || v_lo.dtype() != dtype {
            return Err(SynaptixError::Unsupported("flash_blocks: dtype mismatch q/k/v"));
        }
        if q_lo.dims().len() != 3 || k_lo.dims().len() != 3 || v_lo.dims() != k_lo.dims() {
            return Err(SynaptixError::Unsupported("flash_blocks: ждём q [B,NH,D], k/v [NKV,CAP,D]"));
        }
        if tb_lo.dims().len() != 2 {
            return Err(SynaptixError::Unsupported("flash_blocks: таблица блоков не [B,NB]"));
        }
        if !q_lo.is_contiguous() || !k_lo.is_contiguous() || !v_lo.is_contiguous() || !tb_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        if q_lo.offset() != 0 || k_lo.offset() != 0 || v_lo.offset() != 0 || tb_lo.offset() != 0 {
            return Err(SynaptixError::Unsupported("flash_blocks: ненулевое смещение"));
        }
        let (b, nh, d) = (q_lo.dims()[0], q_lo.dims()[1], q_lo.dims()[2]);
        let (nkv, cap) = (k_lo.dims()[0], k_lo.dims()[1]);
        if k_lo.dims()[2] != d || tb_lo.dims()[0] < row_offset + b {
            return Err(SynaptixError::Unsupported("flash_blocks: несогласованные формы"));
        }
        let nb = tb_lo.dims()[1];
        let q_buf = q_st.as_cuda().ok_or(SynaptixError::Unsupported("flash_blocks: q non-cuda"))?;
        let k_buf = k_st.as_cuda().ok_or(SynaptixError::Unsupported("flash_blocks: k non-cuda"))?;
        let v_buf = v_st.as_cuda().ok_or(SynaptixError::Unsupported("flash_blocks: v non-cuda"))?;
        let tb_buf = tb_st.as_cuda().ok_or(SynaptixError::Unsupported("flash_blocks: table non-cuda"))?;
        let tf_buf = tf_st.as_cuda().ok_or(SynaptixError::Unsupported("flash_blocks: tail_from non-cuda"))?;
        let tl_buf = tl_st.as_cuda().ok_or(SynaptixError::Unsupported("flash_blocks: tail_len non-cuda"))?;
        let ctx = q_buf.device().clone();
        let ord = q_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let out_buf = out_st.as_cuda_mut().ok_or(SynaptixError::Unsupported("flash_blocks: out non-cuda"))?;
        let kernels = crate::ops::attention::sparse::blocks::FlashBlocksKernels::for_context(&ctx)?;
        crate::ops::attention::sparse::blocks::flash_blocks_u8(
            &kernels,
            &stream,
            q_buf.slice(),
            k_buf.slice(),
            v_buf.slice(),
            tb_buf.slice(),
            tf_buf.slice(),
            tl_buf.slice(),
            out_buf.slice_mut(),
            b as u32,
            nh as u32,
            nkv as u32,
            cap as u32,
            d as u32,
            nb as u32,
            ratio as u32,
            scale,
            row_offset as u32,
            dtype,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn flash_attention_blocks_mxfp8_impl(
        &self,
        q: (&Storage, &Layout),
        k: (&Storage, &Layout),
        v: (&Storage, &Layout),
        k_scale: (&Storage, &Layout),
        v_scale: (&Storage, &Layout),
        table: (&Storage, &Layout),
        tail_from: (&Storage, &Layout),
        tail_len: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        ratio: usize,
        scale: f32,
        row_offset: usize,
        _stream: &Stream,
    ) -> Result<()> {
        let (q_st, q_lo) = q;
        let (k_st, k_lo) = k;
        let (v_st, v_lo) = v;
        let (ks_st, ks_lo) = k_scale;
        let (vs_st, vs_lo) = v_scale;
        let (tb_st, tb_lo) = table;
        let (tf_st, _tf_lo) = tail_from;
        let (tl_st, _tl_lo) = tail_len;
        let (out_st, _out_lo) = out;
        let dtype = q_lo.dtype();
        if k_lo.dtype() != DType::MXFP8 || v_lo.dtype() != DType::MXFP8 {
            return Err(SynaptixError::Unsupported("flash_blocks mxfp8: k/v не MXFP8"));
        }
        if q_lo.dims().len() != 3 || k_lo.dims().len() != 3 || v_lo.dims() != k_lo.dims() {
            return Err(SynaptixError::Unsupported(
                "flash_blocks mxfp8: ждём q [B,NH,D], k/v [NKV,CAP,D]",
            ));
        }
        if tb_lo.dims().len() != 2 {
            return Err(SynaptixError::Unsupported("flash_blocks mxfp8: таблица блоков не [B,NB]"));
        }
        if !q_lo.is_contiguous()
            || !k_lo.is_contiguous()
            || !v_lo.is_contiguous()
            || !ks_lo.is_contiguous()
            || !vs_lo.is_contiguous()
            || !tb_lo.is_contiguous()
        {
            return Err(SynaptixError::NonContiguous);
        }
        if q_lo.offset() != 0
            || k_lo.offset() != 0
            || v_lo.offset() != 0
            || ks_lo.offset() != 0
            || vs_lo.offset() != 0
            || tb_lo.offset() != 0
        {
            return Err(SynaptixError::Unsupported("flash_blocks mxfp8: ненулевое смещение"));
        }
        let (b, nh, d) = (q_lo.dims()[0], q_lo.dims()[1], q_lo.dims()[2]);
        let (nkv, cap) = (k_lo.dims()[0], k_lo.dims()[1]);
        if k_lo.dims()[2] != d || tb_lo.dims()[0] < row_offset + b {
            return Err(SynaptixError::Unsupported("flash_blocks mxfp8: несогласованные формы"));
        }
        if d % 32 != 0 {
            return Err(SynaptixError::Unsupported("flash_blocks mxfp8: голова не кратна 32"));
        }
        if ks_lo.dims() != [nkv, cap, d / 32] || vs_lo.dims() != ks_lo.dims() {
            return Err(SynaptixError::Unsupported("flash_blocks mxfp8: форма масштабов"));
        }
        let nb = tb_lo.dims()[1];
        let q_buf = q_st.as_cuda().ok_or(SynaptixError::Unsupported("flash_blocks mxfp8: q non-cuda"))?;
        let k_buf = k_st.as_cuda().ok_or(SynaptixError::Unsupported("flash_blocks mxfp8: k non-cuda"))?;
        let v_buf = v_st.as_cuda().ok_or(SynaptixError::Unsupported("flash_blocks mxfp8: v non-cuda"))?;
        let ks_buf = ks_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("flash_blocks mxfp8: k_scale non-cuda"))?;
        let vs_buf = vs_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("flash_blocks mxfp8: v_scale non-cuda"))?;
        let tb_buf = tb_st.as_cuda().ok_or(SynaptixError::Unsupported("flash_blocks mxfp8: table non-cuda"))?;
        let tf_buf = tf_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("flash_blocks mxfp8: tail_from non-cuda"))?;
        let tl_buf = tl_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("flash_blocks mxfp8: tail_len non-cuda"))?;
        let ctx = q_buf.device().clone();
        let ord = q_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let out_buf = out_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("flash_blocks mxfp8: out non-cuda"))?;
        let kernels = crate::ops::attention::sparse::blocks::FlashBlocksKernels::for_context(&ctx)?;
        crate::ops::attention::sparse::blocks::flash_blocks_mxfp8_u8(
            &kernels,
            &stream,
            q_buf.slice(),
            k_buf.slice(),
            v_buf.slice(),
            ks_buf.slice(),
            vs_buf.slice(),
            tb_buf.slice(),
            tf_buf.slice(),
            tl_buf.slice(),
            out_buf.slice_mut(),
            b as u32,
            nh as u32,
            nkv as u32,
            cap as u32,
            d as u32,
            nb as u32,
            ratio as u32,
            scale,
            row_offset as u32,
            dtype,
        )
    }

    pub(super) fn flash_attention_window_impl(
        &self,
        q: (&Storage, &Layout),
        k: (&Storage, &Layout),
        v: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        scale: f32,
        window: i32,
        causal: bool,
        _stream: &Stream,
    ) -> Result<()> {
        let (q_st, q_lo) = q;
        let (k_st, k_lo) = k;
        let (v_st, v_lo) = v;
        let (out_st, _out_lo) = out;
        let dtype = q_lo.dtype();
        if !matches!(dtype, DType::BF16 | DType::F16) || k_lo.dtype() != dtype || v_lo.dtype() != dtype {
            return Err(SynaptixError::Unsupported("flash_window: f16/bf16 only"));
        }
        if q_lo.dims().len() != 4 || k_lo.dims().len() != 4 || v_lo.dims().len() != 4 {
            return Err(SynaptixError::Unsupported("flash_window: rank-4"));
        }
        let b = q_lo.dims()[0];
        let nh = q_lo.dims()[1];
        let t_q = q_lo.dims()[2];
        let d = q_lo.dims()[3];
        let nkv = k_lo.dims()[1];
        let t_kv = k_lo.dims()[2];
        if d != 128 {
            return Err(SynaptixError::Unsupported("flash_window: HD=128 only"));
        }
        if k_lo.dims()[0] != b || k_lo.dims()[3] != d || v_lo.dims() != k_lo.dims() {
            return Err(SynaptixError::Unsupported("flash_window: k/v shape"));
        }
        if nkv == 0 || nh % nkv != 0 {
            return Err(SynaptixError::Unsupported("flash_window: GQA"));
        }
        if !q_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let derive_tstride = |lo: &Layout| -> Option<u32> {
            let s = lo.strides().as_slice();
            let dd = lo.dims();
            let hd_i = dd[3] as isize;
            let nkv_i = dd[1] as isize;
            if hd_i > 0
                && s[3] == 1
                && s[2] == hd_i
                && s[1] > 0
                && s[1] % hd_i == 0
                && s[0] == nkv_i * s[1]
            {
                Some((s[1] / hd_i) as u32)
            } else {
                None
            }
        };
        let t_stride_k = derive_tstride(k_lo).ok_or(SynaptixError::NonContiguous)?;
        let t_stride_v = derive_tstride(v_lo).ok_or(SynaptixError::NonContiguous)?;
        if t_stride_k != t_stride_v {
            return Err(SynaptixError::Unsupported("flash_window: k/v t_stride"));
        }
        let t_stride = t_stride_k;
        let ctx = q_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("flash_window: q non-cuda"))?
            .device()
            .clone();
        let ord = q_st.as_cuda().ok_or(SynaptixError::Unsupported("cuda: вход не на CUDA"))?.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let q_buf = q_st.as_cuda().ok_or(SynaptixError::Unsupported("cuda: вход не на CUDA"))?;
        let k_buf = k_st.as_cuda().ok_or(SynaptixError::Unsupported("cuda: вход не на CUDA"))?;
        let v_buf = v_st.as_cuda().ok_or(SynaptixError::Unsupported("cuda: вход не на CUDA"))?;
        let out_buf = out_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("flash_window: out non-cuda"))?;
        let kernels = crate::ops::attention::prefill::splitq::FlashSplitQKernels::for_context(&ctx)?;
        crate::ops::attention::prefill::splitq::flash_splitq_window_u8(
            &kernels,
            &stream,
            dtype,
            q_buf.slice(),
            q_lo.byte_offset(),
            k_buf.slice(),
            k_lo.byte_offset(),
            v_buf.slice(),
            v_lo.byte_offset(),
            out_buf.slice_mut(),
            0,
            b as u32,
            nh as u32,
            nkv as u32,
            t_q as u32,
            t_kv as u32,
            scale,
            causal,
            t_stride,
            window,
        )
    }

    pub(super) fn flash_attention_bshd_impl(
        &self,
        q: (&Storage, &Layout),
        k: (&Storage, &Layout),
        v: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        scale: f32,
        causal: bool,
        _stream: &Stream,
    ) -> Result<()> {
        let (q_st, q_lo) = q;
        let (k_st, k_lo) = k;
        let (v_st, v_lo) = v;
        let (out_st, _out_lo) = out;
        let dtype = q_lo.dtype();
        if !matches!(dtype, DType::F16 | DType::BF16) || k_lo.dtype() != dtype || v_lo.dtype() != dtype {
            return Err(SynaptixError::Unsupported("flash_bshd: dtype"));
        }
        if q_lo.dims().len() != 4 || k_lo.dims().len() != 4 || v_lo.dims().len() != 4 {
            return Err(SynaptixError::Unsupported("flash_bshd: rank"));
        }

        let (b, s_q, h, d) = (q_lo.dims()[0], q_lo.dims()[1], q_lo.dims()[2], q_lo.dims()[3]);
        let (s_kv, hkv) = (k_lo.dims()[1], k_lo.dims()[2]);
        if !(d == 64 || d == 128) || k_lo.dims()[0] != b || k_lo.dims()[3] != d || v_lo.dims() != k_lo.dims() {
            return Err(SynaptixError::Unsupported("flash_bshd: shape/HD"));
        }
        if hkv == 0 || h % hkv != 0 {
            return Err(SynaptixError::Unsupported("flash_bshd: GQA"));
        }
        if !q_lo.is_contiguous() || !k_lo.is_contiguous() || !v_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        if q_lo.offset() != 0 || k_lo.offset() != 0 || v_lo.offset() != 0 {
            return Err(SynaptixError::Unsupported("flash_bshd: nonzero offset"));
        }
        let q_buf = q_st.as_cuda().ok_or(SynaptixError::Unsupported("flash_bshd: q non-cuda"))?;
        let k_buf = k_st.as_cuda().ok_or(SynaptixError::Unsupported("flash_bshd: k non-cuda"))?;
        let v_buf = v_st.as_cuda().ok_or(SynaptixError::Unsupported("flash_bshd: v non-cuda"))?;
        let ctx = q_buf.device().clone();
        let ord = q_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let out_buf = out_st.as_cuda_mut().ok_or(SynaptixError::Unsupported("flash_bshd: out non-cuda"))?;
        if fp8_attention_applies(dtype, d, causal, h, hkv, s_q, s_kv) {
            let k8 = crate::ops::attention::prefill::fp8::FlashFp8Kernels::for_dtype(&ctx, dtype)?;
            return crate::ops::attention::prefill::fp8::flash_fp8_bshd(
                &k8, &stream, (q_buf.slice(), 0), (k_buf.slice(), 0), (v_buf.slice(), 0), out_buf.slice_mut(), b, h, s_q, s_kv, scale, true,
            );
        }
        let kernels = crate::ops::attention::prefill::splitq::FlashSplitQKernels::for_context(&ctx)?;
        crate::ops::attention::prefill::splitq::flash_splitq_u8(
            &kernels,
            &stream,
            q_buf.slice(),
            0,
            k_buf.slice(),
            0,
            v_buf.slice(),
            0,
            out_buf.slice_mut(),
            0,
            b as u32,
            h as u32,
            hkv as u32,
            s_q as u32,
            s_kv as u32,
            d as u32,
            scale,
            causal,
            0,
            dtype,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn flash_attention_mxfp8kv_impl(
        &self,
        q: (&Storage, &Layout),
        k: (&Storage, &Layout),
        v: (&Storage, &Layout),
        k_scale: (&Storage, &Layout),
        v_scale: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        scale: f32,
        causal: bool,
        _stream: &Stream,
    ) -> Result<()> {
        let (q_st, q_lo) = q;
        let (k_st, k_lo) = k;
        let (v_st, v_lo) = v;
        let (ks_st, ks_lo) = k_scale;
        let (vs_st, vs_lo) = v_scale;
        let (out_st, _out_lo) = out;
        let q_dtype = q_lo.dtype();
        if !q_dtype.is_float() {
            return Err(SynaptixError::Unsupported("cuda flash mxfp8: q must be float"));
        }
        if k_lo.dtype() != DType::MXFP8 || v_lo.dtype() != DType::MXFP8 {
            return Err(SynaptixError::Unsupported("cuda flash mxfp8: k/v must be MXFP8"));
        }
        if ks_lo.dtype() != DType::U8 || vs_lo.dtype() != DType::U8 {
            return Err(SynaptixError::Unsupported("cuda flash mxfp8: scales must be U8"));
        }
        if q_lo.dims().len() != 4 || k_lo.dims().len() != 4 || v_lo.dims().len() != 4 {
            return Err(SynaptixError::Unsupported("cuda flash mxfp8: expect rank-4 [B,H,T,D]"));
        }
        let b = q_lo.dims()[0];
        let nh = q_lo.dims()[1];
        let t_q = q_lo.dims()[2];
        let d = q_lo.dims()[3];
        let nkv = k_lo.dims()[1];
        let t_kv = k_lo.dims()[2];
        if k_lo.dims()[0] != b || k_lo.dims()[3] != d || v_lo.dims() != k_lo.dims() {
            return Err(SynaptixError::Unsupported("cuda flash mxfp8: k/v shape"));
        }
        if nkv == 0 || nh % nkv != 0 || d == 0 || d > 1024 || d % 32 != 0 {
            return Err(SynaptixError::Unsupported("cuda flash mxfp8: GQA/D/%32 constraints"));
        }
        if !q_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let nb = d / 32;

        let derive_tstride = |lo: &Layout| -> Option<u32> {
            let s = lo.strides().as_slice();
            let dd = lo.dims();
            let hd_i = dd[3] as isize;
            let nkv_i = dd[1] as isize;
            if hd_i > 0
                && s[3] == 1
                && s[2] == hd_i
                && s[1] > 0
                && s[1] % hd_i == 0
                && s[0] == nkv_i * s[1]
            {
                Some((s[1] / hd_i) as u32)
            } else {
                None
            }
        };
        let t_stride_k = derive_tstride(k_lo).ok_or(SynaptixError::NonContiguous)?;
        let t_stride_v = derive_tstride(v_lo).ok_or(SynaptixError::NonContiguous)?;
        if t_stride_k != t_stride_v {
            return Err(SynaptixError::Unsupported("cuda flash mxfp8: k/v t_stride mismatch"));
        }
        let t_stride = t_stride_k;

        let scale_tstride_ok = |lo: &Layout| -> bool {
            let s = lo.strides().as_slice();
            let dd = lo.dims();
            dd.len() == 4
                && dd[3] == nb
                && s[3] == 1
                && s[2] == nb as isize
                && s[1] == (t_stride as isize) * (nb as isize)
                && s[0] == (dd[1] as isize) * s[1]
        };
        if !scale_tstride_ok(ks_lo) || !scale_tstride_ok(vs_lo) {
            return Err(SynaptixError::Unsupported("cuda flash mxfp8: scale layout/t_stride"));
        }

        let ctx = q_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda flash mxfp8: q non-cuda"))?
            .device()
            .clone();
        let ord = q_st.as_cuda().ok_or(SynaptixError::Unsupported("cuda: вход не на CUDA"))?.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;

        let q_buf = q_st.as_cuda().ok_or(SynaptixError::Unsupported("cuda: вход не на CUDA"))?;
        let k_buf = k_st.as_cuda().ok_or(SynaptixError::Unsupported("cuda: вход не на CUDA"))?;
        let v_buf = v_st.as_cuda().ok_or(SynaptixError::Unsupported("cuda: вход не на CUDA"))?;
        let ks_buf = ks_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda flash mxfp8: k_scale non-cuda"))?;
        let vs_buf = vs_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda flash mxfp8: v_scale non-cuda"))?;
        let out_buf = out_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda flash mxfp8: out non-cuda"))?;

        if crate::ops::attention::decode::mxfp8_v2::v2_shape_ok(
            d as u32,
            t_q as u32,
            q_dtype,
            k_lo.byte_offset(),
            v_lo.byte_offset(),
        ) {
            if let Some(k2) =
                crate::ops::attention::decode::mxfp8_v2::FlashDecodeMxfp8V2Kernels::try_for_context(&ctx)
            {
                return crate::ops::attention::decode::mxfp8_v2::flash_decode_mxfp8_v2_u8(
                    &k2,
                    &stream,
                    q_buf.slice(),
                    q_lo.byte_offset(),
                    k_buf.slice(),
                    k_lo.byte_offset(),
                    v_buf.slice(),
                    v_lo.byte_offset(),
                    ks_buf.slice(),
                    ks_lo.byte_offset(),
                    vs_buf.slice(),
                    vs_lo.byte_offset(),
                    out_buf.slice_mut(),
                    0,
                    b as u32,
                    nh as u32,
                    nkv as u32,
                    t_q as u32,
                    t_kv as u32,
                    d as u32,
                    scale,
                    causal,
                    t_stride,
                    q_dtype,
                );
            }
        }

        if t_q > 1
            && crate::ops::attention::prefill::mxfp8_splitq::splitq_shape_ok(
                d as u32,
                q_dtype,
                k_lo.byte_offset(),
                v_lo.byte_offset(),
                ks_lo.byte_offset(),
                vs_lo.byte_offset(),
            )
        {
            if let Some(k2) =
                crate::ops::attention::prefill::mxfp8_splitq::FlashMxfp8SplitqKernels::try_for_context(&ctx)
            {
                return crate::ops::attention::prefill::mxfp8_splitq::flash_mxfp8_splitq_u8(
                    &k2,
                    &stream,
                    q_buf.slice(),
                    q_lo.byte_offset(),
                    k_buf.slice(),
                    k_lo.byte_offset(),
                    v_buf.slice(),
                    v_lo.byte_offset(),
                    ks_buf.slice(),
                    ks_lo.byte_offset(),
                    vs_buf.slice(),
                    vs_lo.byte_offset(),
                    out_buf.slice_mut(),
                    0,
                    b as u32,
                    nh as u32,
                    nkv as u32,
                    t_q as u32,
                    t_kv as u32,
                    d as u32,
                    scale,
                    causal,
                    t_stride,
                    q_dtype,
                );
            }
        }

        if t_q > 1 && (d == 128 || d == 256) {
            let kernels =
                crate::ops::attention::prefill::mxfp8::FlashMxfp8PrefillKernels::for_context(&ctx)?;
            return crate::ops::attention::prefill::mxfp8::flash_mxfp8_prefill_u8(
                &kernels,
                &stream,
                q_buf.slice(),
                q_lo.byte_offset(),
                k_buf.slice(),
                k_lo.byte_offset(),
                v_buf.slice(),
                v_lo.byte_offset(),
                ks_buf.slice(),
                ks_lo.byte_offset(),
                vs_buf.slice(),
                vs_lo.byte_offset(),
                out_buf.slice_mut(),
                0,
                b as u32,
                nh as u32,
                nkv as u32,
                t_q as u32,
                t_kv as u32,
                d as u32,
                scale,
                causal,
                t_stride,
                q_dtype,
            );
        }
        let rows = (b * nh * t_q) as u32;
        let split_k = if t_q == 1 {
            let occ = (128 / rows.max(1)).max(1);
            let long = (t_kv as u32).div_ceil(2048);
            occ.max(long).clamp(1, 32)
        } else {
            1
        };
        let kernels = crate::ops::attention::decode::dense::FlashDecodeKernels::for_context(&ctx)?;
        crate::ops::attention::decode::dense::flash_decode_mxfp8_u8(
            &kernels,
            &stream,
            q_buf.slice(),
            q_lo.byte_offset(),
            k_buf.slice(),
            k_lo.byte_offset(),
            v_buf.slice(),
            v_lo.byte_offset(),
            ks_buf.slice(),
            ks_lo.byte_offset(),
            vs_buf.slice(),
            vs_lo.byte_offset(),
            out_buf.slice_mut(),
            0,
            b as u32,
            nh as u32,
            nkv as u32,
            t_q as u32,
            t_kv as u32,
            d as u32,
            scale,
            causal,
            split_k,
            t_stride,
            q_dtype,
        )
    }

}
