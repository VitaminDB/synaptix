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
        let fa4_ok =
            (dtype == DType::BF16 || dtype == DType::F16) && (d == 64 || d == 128 || d == 256);
        let use_fa4 = match mode() {
            AttnMode::Auto => t_q > 1 && fa4_ok,
            AttnMode::Fa4 | AttnMode::Fa2 => fa4_ok,
            AttnMode::FlashDecode => false,
        };
        if use_fa4 {
            let kernels = crate::ops::attention::prefill::fa4::FlashSplitQKernels::for_context(&ctx)?;
            return crate::ops::attention::prefill::fa4::flash_splitq_u8(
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
        let kernels = crate::ops::attention::prefill::fa4::FlashSplitQKernels::for_context(&ctx)?;
        crate::ops::attention::prefill::fa4::flash_splitq_window_u8(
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
        if !(d == 64 || d == 128 || d == 256) || k_lo.dims()[0] != b || k_lo.dims()[3] != d || v_lo.dims() != k_lo.dims() {
            return Err(SynaptixError::Unsupported("flash_bshd: shape/HD"));
        }
        if hkv == 0 || h % hkv != 0 {
            return Err(SynaptixError::Unsupported("flash_bshd: GQA"));
        }
        let q_buf = q_st.as_cuda().ok_or(SynaptixError::Unsupported("flash_bshd: q non-cuda"))?;
        let k_buf = k_st.as_cuda().ok_or(SynaptixError::Unsupported("flash_bshd: k non-cuda"))?;
        let v_buf = v_st.as_cuda().ok_or(SynaptixError::Unsupported("flash_bshd: v non-cuda"))?;
        let ctx = q_buf.device().clone();
        let ord = q_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let out_buf = out_st.as_cuda_mut().ok_or(SynaptixError::Unsupported("flash_bshd: out non-cuda"))?;
        if d == 256 {
            let bshd_strides = |lo: &Layout, nh_l: usize| -> Result<[i64; 3]> {
                let s = lo.strides().as_slice();
                if s[3] != 1 || s[2] != 256 || s[1] < (nh_l * 256) as isize {
                    return Err(SynaptixError::NonContiguous);
                }
                Ok([s[0] as i64, s[2] as i64, s[1] as i64])
            };
            let q_st3 = bshd_strides(q_lo, h)?;
            let k_st3 = bshd_strides(k_lo, hkv)?;
            let v_st3 = bshd_strides(v_lo, hkv)?;
            if k_st3 != v_st3 {
                return Err(SynaptixError::Unsupported("flash_bshd: k/v stride mismatch"));
            }
            let o_st3 = [(s_q * h * 256) as i64, 256i64, (h * 256) as i64];
            let k256 = crate::ops::attention::prefill::fa4::FlashHd256Kernels::for_context(&ctx)?;
            return crate::ops::attention::prefill::fa4::flash_hd256_strided(
                &k256,
                &stream,
                dtype,
                dptr(q_st, q_lo.byte_offset(), "flash_hd256: q")?,
                dptr(k_st, k_lo.byte_offset(), "flash_hd256: k")?,
                dptr(v_st, v_lo.byte_offset(), "flash_hd256: v")?,
                dptr(out_st, 0, "flash_hd256: out")?,
                b as u32,
                h as u32,
                hkv as u32,
                s_q as u32,
                s_kv as u32,
                scale,
                causal,
                q_st3,
                k_st3,
                o_st3,
            );
        }
        if !q_lo.is_contiguous() || !k_lo.is_contiguous() || !v_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        if q_lo.offset() != 0 || k_lo.offset() != 0 || v_lo.offset() != 0 {
            return Err(SynaptixError::Unsupported("flash_bshd: nonzero offset"));
        }
        if fp8_attention_applies(dtype, d, causal, h, hkv, s_q, s_kv) {
            let k8 = crate::ops::attention::prefill::fp8::FlashFp8Kernels::for_dtype(&ctx, dtype)?;
            return crate::ops::attention::prefill::fp8::flash_fp8_bshd(
                &k8, &stream, (q_buf.slice(), 0), (k_buf.slice(), 0), (v_buf.slice(), 0), out_buf.slice_mut(), b, h, s_q, s_kv, scale, true,
            );
        }
        let kernels = crate::ops::attention::prefill::fa4::FlashSplitQKernels::for_context(&ctx)?;
        crate::ops::attention::prefill::fa4::flash_splitq_u8(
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
    pub(super) fn flash_attention_varlen_bshd_impl(
        &self,
        q: (&Storage, &Layout),
        k: (&Storage, &Layout),
        v: (&Storage, &Layout),
        tile_meta: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        scale: f32,
        _stream: &Stream,
    ) -> Result<()> {
        let (q_st, q_lo) = q;
        let (k_st, k_lo) = k;
        let (v_st, v_lo) = v;
        let (m_st, m_lo) = tile_meta;
        let (out_st, _out_lo) = out;
        let dtype = q_lo.dtype();
        if !matches!(dtype, DType::F16 | DType::BF16)
            || k_lo.dtype() != dtype
            || v_lo.dtype() != dtype
            || m_lo.dtype() != DType::U32
        {
            return Err(SynaptixError::Unsupported("flash_varlen_bshd: dtype"));
        }
        if q_lo.dims().len() != 3 || k_lo.dims().len() != 3 || v_lo.dims().len() != 3 || m_lo.dims().len() != 2 || m_lo.dims()[1] != 3 {
            return Err(SynaptixError::Unsupported("flash_varlen_bshd: rank/shape"));
        }
        let (n_tok, h, d) = (q_lo.dims()[0], q_lo.dims()[1], q_lo.dims()[2]);
        let hkv = k_lo.dims()[1];
        if !(d == 64 || d == 128) || k_lo.dims()[0] != n_tok || k_lo.dims()[2] != d || v_lo.dims() != k_lo.dims() {
            return Err(SynaptixError::Unsupported("flash_varlen_bshd: shape/HD"));
        }
        if hkv == 0 || h % hkv != 0 {
            return Err(SynaptixError::Unsupported("flash_varlen_bshd: GQA"));
        }
        if !q_lo.is_contiguous() || !k_lo.is_contiguous() || !v_lo.is_contiguous() || !m_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        if q_lo.offset() != 0 || k_lo.offset() != 0 || v_lo.offset() != 0 || m_lo.offset() != 0 {
            return Err(SynaptixError::Unsupported("flash_varlen_bshd: nonzero offset"));
        }
        let num_tiles = m_lo.dims()[0];
        let q_buf = q_st.as_cuda().ok_or(SynaptixError::Unsupported("flash_varlen_bshd: q non-cuda"))?;
        let k_buf = k_st.as_cuda().ok_or(SynaptixError::Unsupported("flash_varlen_bshd: k non-cuda"))?;
        let v_buf = v_st.as_cuda().ok_or(SynaptixError::Unsupported("flash_varlen_bshd: v non-cuda"))?;
        let m_buf = m_st.as_cuda().ok_or(SynaptixError::Unsupported("flash_varlen_bshd: meta non-cuda"))?;
        let ctx = q_buf.device().clone();
        let ord = q_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let out_buf = out_st.as_cuda_mut().ok_or(SynaptixError::Unsupported("flash_varlen_bshd: out non-cuda"))?;
        let kernels = crate::ops::attention::prefill::fa4::FlashSplitQKernels::for_context(&ctx)?;
        crate::ops::attention::prefill::fa4::flash_splitq_varlen_bshd_u8(
            &kernels,
            &stream,
            q_buf.slice(),
            k_buf.slice(),
            v_buf.slice(),
            out_buf.slice_mut(),
            m_buf.slice(),
            n_tok,
            num_tiles as u32,
            h as u32,
            hkv as u32,
            d as u32,
            scale,
            dtype,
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
            && crate::ops::attention::prefill::mxfp8::splitq::splitq_shape_ok(
                d as u32,
                q_dtype,
                k_lo.byte_offset(),
                v_lo.byte_offset(),
                ks_lo.byte_offset(),
                vs_lo.byte_offset(),
            )
        {
            if let Some(k2) =
                crate::ops::attention::prefill::mxfp8::splitq::FlashMxfp8SplitqKernels::try_for_context(&ctx)
            {
                return crate::ops::attention::prefill::mxfp8::splitq::flash_mxfp8_splitq_u8(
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
                crate::ops::attention::prefill::mxfp8::fallback::FlashMxfp8PrefillKernels::for_context(&ctx)?;
            return crate::ops::attention::prefill::mxfp8::fallback::flash_mxfp8_prefill_u8(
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

    #[allow(clippy::too_many_arguments)]
    pub(super) fn flash_attention_nvfp4kv_impl(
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
        if !matches!(q_dtype, DType::BF16 | DType::F16) {
            return Err(SynaptixError::Unsupported("cuda flash nvfp4: q must be BF16/F16"));
        }
        if k_lo.dtype() != DType::U8 || v_lo.dtype() != DType::U8 || ks_lo.dtype() != DType::U8 || vs_lo.dtype() != DType::U8 {
            return Err(SynaptixError::Unsupported("cuda flash nvfp4: k/v/scales must be U8"));
        }
        if q_lo.dims().len() != 4 || k_lo.dims().len() != 4 || v_lo.dims() != k_lo.dims() {
            return Err(SynaptixError::Unsupported("cuda flash nvfp4: rank-4"));
        }
        let (b, nh, t_q, d) = (q_lo.dims()[0], q_lo.dims()[1], q_lo.dims()[2], q_lo.dims()[3]);
        let (nkv, t_kv, half_d) = (k_lo.dims()[1], k_lo.dims()[2], k_lo.dims()[3]);
        if d != 128 || half_d != 64 || k_lo.dims()[0] != b || nkv == 0 || nh % nkv != 0 {
            return Err(SynaptixError::Unsupported("cuda flash nvfp4: hd=128 and GQA"));
        }
        if !q_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let nb = d / 16;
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
        let t_stride = derive_tstride(k_lo).ok_or(SynaptixError::NonContiguous)?;
        if derive_tstride(v_lo) != Some(t_stride) {
            return Err(SynaptixError::Unsupported("cuda flash nvfp4: k/v t_stride mismatch"));
        }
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
            return Err(SynaptixError::Unsupported("cuda flash nvfp4: scale layout/t_stride"));
        }
        let (ctx, stream) = ctx_stream_of(q_st, "flash_nvfp4kv")?;
        if t_q == 1 && b == 1 && causal && t_kv > 256 && nh / nkv == 16 {
            let kk = crate::ops::attention::decode::gqa::FlashDecodeGqaKernels::for_context(&ctx)?;
            if kk.supports(d as u32, 16, 2) {
                let splits = (t_kv.div_ceil(2048)).clamp(8, 64);
                let s_part = synaptix_core::tensor::decode_fused::dec_flash_gqa_partials(16, splits);
                let dev = q_st.device();
                let mut tc = self.alloc_uninit(4, dev)?;
                let tc_bytes = (t_kv as u32).to_ne_bytes();
                if let Some(cb) = tc.as_cuda_mut() {
                    stream.memcpy_htod(&tc_bytes, cb.slice_mut())
                        .map_err(|e| SynaptixError::Cuda(format!("flash_nvfp4kv tkv htod: {e:?}")))?;
                }
                let pm = self.alloc_uninit(nh * s_part * 4, dev)?;
                let pl = self.alloc_uninit(nh * s_part * 4, dev)?;
                let pa = self.alloc_uninit(nh * s_part * d * 4, dev)?;
                return crate::ops::attention::decode::gqa::flash_decode_gqa(
                    &kk,
                    &stream,
                    q_dtype == DType::F16,
                    dptr(q_st, q_lo.byte_offset(), "flash_nvfp4kv: q")?,
                    dptr(k_st, k_lo.byte_offset(), "flash_nvfp4kv: k")?,
                    dptr(v_st, v_lo.byte_offset(), "flash_nvfp4kv: v")?,
                    dptr(ks_st, ks_lo.byte_offset(), "flash_nvfp4kv: ks")?,
                    dptr(vs_st, vs_lo.byte_offset(), "flash_nvfp4kv: vs")?,
                    2,
                    dptr(&tc, 0, "flash_nvfp4kv: tc")?,
                    scale,
                    0,
                    t_stride,
                    nh as u32,
                    nkv as u32,
                    d as u32,
                    splits as u32,
                    dptr(&pm, 0, "flash_nvfp4kv: pm")?,
                    dptr(&pl, 0, "flash_nvfp4kv: pl")?,
                    dptr(&pa, 0, "flash_nvfp4kv: pa")?,
                    0,
                    0,
                    dptr(out_st, 0, "flash_nvfp4kv: out")?,
                    0,
                    0,
                );
            }
        }
        if t_q <= 16 {
            let kk = crate::ops::attention::decode::nvfp4_gqa::FlashNvfp4GqaKernels::for_context(&ctx)?;
            let (bm, m_tiles, split_k) = kk.plan_split_k(b as u32, nh as u32, nkv as u32, t_q as u32, t_kv as u32);
            let dev = q_st.device();
            let (_pm_hold, _pl_hold, _pa_hold, pm_ptr, pl_ptr, pa_ptr) = if split_k > 1 {
                let n_part = b * nh * t_q * (split_k as usize);
                let pm = self.alloc_uninit(n_part * 4, dev)?;
                let pl = self.alloc_uninit(n_part * 4, dev)?;
                let pa = self.alloc_uninit(n_part * d * 4, dev)?;
                let pmp = dptr(&pm, 0, "flash_nvfp4_gqa: pm")?;
                let plp = dptr(&pl, 0, "flash_nvfp4_gqa: pl")?;
                let pap = dptr(&pa, 0, "flash_nvfp4_gqa: pa")?;
                (Some(pm), Some(pl), Some(pa), pmp, plp, pap)
            } else {
                (None, None, None, 0u64, 0u64, 0u64)
            };
            return crate::ops::attention::decode::nvfp4_gqa::flash_nvfp4_gqa_splitkv(
                &kk,
                &stream,
                q_dtype,
                dptr(q_st, q_lo.byte_offset(), "flash_nvfp4_gqa: q")?,
                dptr(k_st, k_lo.byte_offset(), "flash_nvfp4_gqa: k")?,
                dptr(v_st, v_lo.byte_offset(), "flash_nvfp4_gqa: v")?,
                dptr(ks_st, ks_lo.byte_offset(), "flash_nvfp4_gqa: ks")?,
                dptr(vs_st, vs_lo.byte_offset(), "flash_nvfp4_gqa: vs")?,
                dptr(out_st, 0, "flash_nvfp4_gqa: out")?,
                pm_ptr,
                pl_ptr,
                pa_ptr,
                b as u32,
                nh as u32,
                nkv as u32,
                t_q as u32,
                t_kv as u32,
                scale,
                causal,
                t_stride,
                bm,
                m_tiles,
                split_k,
            );
        }
        let q_buf = q_st.as_cuda().ok_or(SynaptixError::Unsupported("cuda flash nvfp4: q non-cuda"))?;
        let k_buf = k_st.as_cuda().ok_or(SynaptixError::Unsupported("cuda flash nvfp4: k non-cuda"))?;
        let v_buf = v_st.as_cuda().ok_or(SynaptixError::Unsupported("cuda flash nvfp4: v non-cuda"))?;
        let ks_buf = ks_st.as_cuda().ok_or(SynaptixError::Unsupported("cuda flash nvfp4: ks non-cuda"))?;
        let vs_buf = vs_st.as_cuda().ok_or(SynaptixError::Unsupported("cuda flash nvfp4: vs non-cuda"))?;
        let out_buf = out_st.as_cuda_mut().ok_or(SynaptixError::Unsupported("cuda flash nvfp4: out non-cuda"))?;
        let kernels = crate::ops::attention::prefill::nvfp4::splitq::FlashNvfp4SplitqKernels::for_context(&ctx)?;
        crate::ops::attention::prefill::nvfp4::splitq::flash_nvfp4_splitq_u8(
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
        )
    }

}
