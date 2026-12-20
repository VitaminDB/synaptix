use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};
use synaptix_core::stream::Stream;
use synaptix_core::tensor::layout::Layout;
use synaptix_core::tensor::storage::Storage;
use super::*;

impl CudaBackend {

    pub(super) fn kv_append_impl(
        &self,
        dst: (&mut Storage, &Layout),
        src: (&Storage, &Layout),
        seq_pos: usize,
        _stream: &Stream,
    ) -> Result<()> {
        let (dst_st, dst_lo) = dst;
        let (src_st, src_lo) = src;
        let dtype = dst_lo.dtype();
        if src_lo.dtype() != dtype {
            return Err(SynaptixError::Unsupported(
                "cuda kv_append: dtype mismatch src/dst",
            ));
        }
        if dst_lo.dims().len() != 4 || src_lo.dims().len() != 4 {
            return Err(SynaptixError::Unsupported(
                "cuda kv_append: expect rank-4 [B,nkv,T,hd]",
            ));
        }
        if !dst_lo.is_contiguous() || !src_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let (b, nkv, max_seq, hd) = (
            dst_lo.dims()[0],
            dst_lo.dims()[1],
            dst_lo.dims()[2],
            dst_lo.dims()[3],
        );
        let (sb, snkv, t_new, shd) = (
            src_lo.dims()[0],
            src_lo.dims()[1],
            src_lo.dims()[2],
            src_lo.dims()[3],
        );
        if sb != b || snkv != nkv || shd != hd {
            return Err(SynaptixError::Unsupported(
                "cuda kv_append: src/dst shape mismatch",
            ));
        }
        if seq_pos + t_new > max_seq {
            return Err(SynaptixError::Other(format!(
                "cuda kv_append: seq_pos {seq_pos} + t_new {t_new} > max_seq {max_seq}"
            )));
        }
        let cuda = dst_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda kv_append: dst non-cuda"))?;
        let ctx = cuda.device().clone();
        let ord = cuda.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::ops::kv::append::KvAppendKernels::for_context(&ctx)?;
        let src_buf = src_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda kv_append: src non-cuda"))?;
        let dst_buf = dst_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda kv_append: dst non-cuda"))?;
        crate::ops::kv::append::append_u8(
            &kernels,
            &stream,
            src_buf.slice(),
            src_lo.byte_offset(),
            dst_buf.slice_mut(),
            dst_lo.byte_offset(),
            b as u32,
            nkv as u32,
            t_new as u32,
            hd as u32,
            max_seq as u32,
            seq_pos as u32,
            dtype,
        )
    }

    pub(super) fn kv_append_dev_impl(
        &self,
        dst: (&mut Storage, &Layout),
        src: (&Storage, &Layout),
        seq_pos: (&Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        let (dst_st, dst_lo) = dst;
        let (src_st, src_lo) = src;
        let (sp_st, sp_lo) = seq_pos;
        let dtype = dst_lo.dtype();
        if src_lo.dtype() != dtype {
            return Err(SynaptixError::Unsupported(
                "cuda kv_append_dev: dtype mismatch src/dst",
            ));
        }
        if sp_lo.dtype() != DType::U32 {
            return Err(SynaptixError::Unsupported(
                "cuda kv_append_dev: seq_pos must be U32",
            ));
        }
        if dst_lo.dims().len() != 4 || src_lo.dims().len() != 4 {
            return Err(SynaptixError::Unsupported(
                "cuda kv_append_dev: expect rank-4 [B,nkv,T,hd]",
            ));
        }
        if !dst_lo.is_contiguous() || !src_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let (b, nkv, max_seq, hd) = (
            dst_lo.dims()[0],
            dst_lo.dims()[1],
            dst_lo.dims()[2],
            dst_lo.dims()[3],
        );
        let (sb, snkv, t_new, shd) = (
            src_lo.dims()[0],
            src_lo.dims()[1],
            src_lo.dims()[2],
            src_lo.dims()[3],
        );
        if sb != b || snkv != nkv || shd != hd {
            return Err(SynaptixError::Unsupported(
                "cuda kv_append_dev: src/dst shape mismatch",
            ));
        }
        let cuda = dst_st.as_cuda().ok_or(SynaptixError::Unsupported(
            "cuda kv_append_dev: dst non-cuda",
        ))?;
        let ctx = cuda.device().clone();
        let ord = cuda.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::ops::kv::append::KvAppendKernels::for_context(&ctx)?;
        let sp_buf = sp_st.as_cuda().ok_or(SynaptixError::Unsupported(
            "cuda kv_append_dev: seq_pos non-cuda",
        ))?;
        let sp_off = sp_lo.byte_offset();
        let sp_view = unsafe {
            sp_buf
                .slice()
                .slice(sp_off..sp_off + 4)
                .transmute::<u32>(1)
                .ok_or_else(|| SynaptixError::Cuda("kv_append_dev: transmute seq_pos".into()))?
        };
        let src_buf = src_st.as_cuda().ok_or(SynaptixError::Unsupported(
            "cuda kv_append_dev: src non-cuda",
        ))?;
        let dst_buf = dst_st.as_cuda_mut().ok_or(SynaptixError::Unsupported(
            "cuda kv_append_dev: dst non-cuda",
        ))?;
        crate::ops::kv::append::append_u8_dev(
            &kernels,
            &stream,
            src_buf.slice(),
            src_lo.byte_offset(),
            dst_buf.slice_mut(),
            dst_lo.byte_offset(),
            b as u32,
            nkv as u32,
            t_new as u32,
            hd as u32,
            max_seq as u32,
            &sp_view,
            dtype,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn flash_attention_window_dev_impl(
        &self,
        q: (&Storage, &Layout),
        k: (&Storage, &Layout),
        v: (&Storage, &Layout),
        t_cache: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        scale: f32,
        window: i32,
        causal: bool,
        _stream: &Stream,
    ) -> Result<()> {
        let (q_st, q_lo) = q;
        let (k_st, k_lo) = k;
        let (v_st, v_lo) = v;
        let (tc_st, tc_lo) = t_cache;
        let (out_st, _out_lo) = out;
        let dtype = q_lo.dtype();
        if !matches!(dtype, DType::BF16 | DType::F16) || k_lo.dtype() != dtype || v_lo.dtype() != dtype {
            return Err(SynaptixError::Unsupported("flash_window_dev: f16/bf16 only"));
        }
        if tc_lo.dtype() != DType::U32 {
            return Err(SynaptixError::Unsupported("flash_window_dev: t_cache must be U32"));
        }
        if q_lo.dims().len() != 4 || k_lo.dims().len() != 4 || v_lo.dims().len() != 4 {
            return Err(SynaptixError::Unsupported("flash_window_dev: rank-4"));
        }
        let b = q_lo.dims()[0];
        let nh = q_lo.dims()[1];
        let t_q = q_lo.dims()[2];
        let d = q_lo.dims()[3];
        let nkv = k_lo.dims()[1];
        if d != 128 && d != 256 {
            return Err(SynaptixError::Unsupported("flash_window_dev: HD 128/256 only"));
        }
        if k_lo.dims()[0] != b || k_lo.dims()[3] != d || v_lo.dims() != k_lo.dims() {
            return Err(SynaptixError::Unsupported("flash_window_dev: k/v shape"));
        }
        if nkv == 0 || nh % nkv != 0 {
            return Err(SynaptixError::Unsupported("flash_window_dev: GQA"));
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
            return Err(SynaptixError::Unsupported("flash_window_dev: k/v t_stride"));
        }
        let ctx = q_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("flash_window_dev: q non-cuda"))?
            .device()
            .clone();
        let ord = q_st.as_cuda().ok_or(SynaptixError::Unsupported("cuda: вход не на CUDA"))?.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let tc_buf = tc_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("flash_window_dev: t_cache non-cuda"))?;
        let q_buf = q_st.as_cuda().ok_or(SynaptixError::Unsupported("cuda: вход не на CUDA"))?;
        let k_buf = k_st.as_cuda().ok_or(SynaptixError::Unsupported("cuda: вход не на CUDA"))?;
        let v_buf = v_st.as_cuda().ok_or(SynaptixError::Unsupported("cuda: вход не на CUDA"))?;
        let out_buf = out_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("flash_window_dev: out non-cuda"))?;
        let kernels = crate::ops::attention::prefill::fa4::FlashSplitQKernels::for_context(&ctx)?;
        crate::ops::attention::prefill::fa4::flash_splitq_window_u8_dev(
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
            tc_buf.slice(),
            tc_lo.byte_offset(),
            b as u32,
            nh as u32,
            nkv as u32,
            t_q as u32,
            scale,
            causal,
            t_stride_k,
            window,
            d as u32,
        )
    }

    pub(super) fn flash_attention_dev_impl(
        &self,
        q: (&Storage, &Layout),
        k: (&Storage, &Layout),
        v: (&Storage, &Layout),
        t_cache: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        scale: f32,
        causal: bool,
        _stream: &Stream,
    ) -> Result<()> {
        let (q_st, q_lo) = q;
        let (k_st, k_lo) = k;
        let (v_st, v_lo) = v;
        let (tc_st, tc_lo) = t_cache;
        let (out_st, _out_lo) = out;
        let dtype = q_lo.dtype();
        if k_lo.dtype() != dtype || v_lo.dtype() != dtype {
            return Err(SynaptixError::Unsupported(
                "cuda flash_dev: dtype mismatch q/k/v",
            ));
        }
        if tc_lo.dtype() != DType::U32 {
            return Err(SynaptixError::Unsupported(
                "cuda flash_dev: t_cache must be U32",
            ));
        }
        if q_lo.dims().len() != 4 || k_lo.dims().len() != 4 || v_lo.dims().len() != 4 {
            return Err(SynaptixError::Unsupported(
                "cuda flash_dev: expect rank-4 [B,H,T,D]",
            ));
        }
        let b = q_lo.dims()[0];
        let nh = q_lo.dims()[1];
        let t_q = q_lo.dims()[2];
        let d = q_lo.dims()[3];
        let nkv = k_lo.dims()[1];
        if k_lo.dims()[0] != b || k_lo.dims()[3] != d || v_lo.dims() != k_lo.dims() {
            return Err(SynaptixError::Unsupported("cuda flash_dev: k/v shape"));
        }
        if nkv == 0 || nh % nkv != 0 || d == 0 || d > 1024 {
            return Err(SynaptixError::Unsupported(
                "cuda flash_dev: GQA/D constraints",
            ));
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
                "cuda flash_dev: k/v t_stride mismatch",
            ));
        }
        let t_stride = t_stride_k;

        let rows = (b * nh * t_q) as u32;
        let split_k = {
            let occ = (128 / rows.max(1)).max(1);
            let warp = t_q == 1 && matches!(d, 32 | 64 | 128 | 256) && crate::ops::attention::decode::dense::dense::warp_decode_on();
            let chunk = if warp { 512 } else { 2048 };
            let long = t_stride.div_ceil(chunk);
            occ.max(long).clamp(1, 32)
        };
        let ctx = q_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda flash_dev: q non-cuda"))?
            .device()
            .clone();
        let ord = q_st.as_cuda().ok_or(SynaptixError::Unsupported("cuda: вход не на CUDA"))?.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let tc_buf = tc_st.as_cuda().ok_or(SynaptixError::Unsupported(
            "cuda flash_dev: t_cache non-cuda",
        ))?;
        let tc_off = tc_lo.byte_offset();
        let tc_view = unsafe {
            tc_buf
                .slice()
                .slice(tc_off..tc_off + 4)
                .transmute::<u32>(1)
                .ok_or_else(|| SynaptixError::Cuda("flash_dev: transmute t_cache".into()))?
        };
        let q_buf = q_st.as_cuda().ok_or(SynaptixError::Unsupported("cuda: вход не на CUDA"))?;
        let k_buf = k_st.as_cuda().ok_or(SynaptixError::Unsupported("cuda: вход не на CUDA"))?;
        let v_buf = v_st.as_cuda().ok_or(SynaptixError::Unsupported("cuda: вход не на CUDA"))?;
        let out_buf = out_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda flash_dev: out non-cuda"))?;
        let kernels = crate::ops::attention::decode::dense::FlashDecodeKernels::for_context(&ctx)?;
        crate::ops::attention::decode::dense::flash_decode_u8_dev(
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
            &tc_view,
            d as u32,
            scale,
            causal,
            split_k,
            t_stride,
            dtype,
        )
    }

    pub(super) fn flash_attention_prefill_dev_impl(
        &self,
        q: (&Storage, &Layout),
        k: (&Storage, &Layout),
        v: (&Storage, &Layout),
        t_cache: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        scale: f32,
        causal: bool,
        _stream: &Stream,
    ) -> Result<()> {
        let (q_st, q_lo) = q;
        let (k_st, k_lo) = k;
        let (v_st, v_lo) = v;
        let (tc_st, tc_lo) = t_cache;
        let (out_st, _out_lo) = out;
        let dtype = q_lo.dtype();
        if k_lo.dtype() != dtype || v_lo.dtype() != dtype {
            return Err(SynaptixError::Unsupported(
                "cuda flash_prefill_dev: dtype mismatch q/k/v",
            ));
        }
        if tc_lo.dtype() != DType::U32 {
            return Err(SynaptixError::Unsupported(
                "cuda flash_prefill_dev: t_cache must be U32",
            ));
        }
        if !matches!(dtype, DType::F16 | DType::BF16) {
            return Err(SynaptixError::Unsupported(
                "cuda flash_prefill_dev: tensor-core path требует F16/BF16",
            ));
        }
        if q_lo.dims().len() != 4 || k_lo.dims().len() != 4 || v_lo.dims().len() != 4 {
            return Err(SynaptixError::Unsupported(
                "cuda flash_prefill_dev: expect rank-4 [B,H,T,D]",
            ));
        }
        let b = q_lo.dims()[0];
        let nh = q_lo.dims()[1];
        let t_q = q_lo.dims()[2];
        let d = q_lo.dims()[3];
        let nkv = k_lo.dims()[1];
        if k_lo.dims()[0] != b || k_lo.dims()[3] != d || v_lo.dims() != k_lo.dims() {
            return Err(SynaptixError::Unsupported(
                "cuda flash_prefill_dev: k/v shape",
            ));
        }
        if nkv == 0 || nh % nkv != 0 {
            return Err(SynaptixError::Unsupported(
                "cuda flash_prefill_dev: GQA constraint NH % NKV == 0",
            ));
        }
        if !matches!(d, 64 | 128 | 256 | 512) {
            return Err(SynaptixError::Unsupported(
                "cuda flash_prefill_dev: HD must be 64, 128, 256 or 512",
            ));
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
                "cuda flash_prefill_dev: k/v t_stride mismatch",
            ));
        }
        let t_stride = t_stride_k;
        let ctx = q_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported(
                "cuda flash_prefill_dev: q non-cuda",
            ))?
            .device()
            .clone();
        let ord = q_st.as_cuda().ok_or(SynaptixError::Unsupported("cuda: вход не на CUDA"))?.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let q_buf = q_st.as_cuda().ok_or(SynaptixError::Unsupported("cuda: вход не на CUDA"))?;
        let k_buf = k_st.as_cuda().ok_or(SynaptixError::Unsupported("cuda: вход не на CUDA"))?;
        let v_buf = v_st.as_cuda().ok_or(SynaptixError::Unsupported("cuda: вход не на CUDA"))?;
        let tc_buf = tc_st.as_cuda().ok_or(SynaptixError::Unsupported(
            "cuda flash_prefill_dev: t_cache non-cuda",
        ))?;
        let out_buf = out_st.as_cuda_mut().ok_or(SynaptixError::Unsupported(
            "cuda flash_prefill_dev: out non-cuda",
        ))?;
        let kernels = crate::ops::attention::prefill::fa4::FlashSplitQKernels::for_context(&ctx)?;
        if d == 512 {
            return crate::ops::attention::prefill::fa4::flash_splitq_hd512_u8(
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
                crate::ops::attention::prefill::fa4::Hd512Tkv::Device(tc_buf.slice(), tc_lo.byte_offset()),
                b as u32,
                nh as u32,
                nkv as u32,
                t_q as u32,
                scale,
                causal,
                t_stride,
            );
        }
        crate::ops::attention::prefill::fa4::flash_splitq_u8_dev(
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
            tc_buf.slice(),
            tc_lo.byte_offset(),
            b as u32,
            nh as u32,
            nkv as u32,
            t_q as u32,
            d as u32,
            scale,
            causal,
            t_stride,
            dtype,
        )
    }

    pub(super) fn kv_append_quant_mxfp8_dev_impl(
        &self,
        dst: (&mut Storage, &Layout),
        scale_dst: (&mut Storage, &Layout),
        src: (&Storage, &Layout),
        seq_pos: (&Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        let (dst_st, dst_lo) = dst;
        let (sc_st, sc_lo) = scale_dst;
        let (src_st, src_lo) = src;
        let (sp_st, sp_lo) = seq_pos;
        if dst_lo.dtype() != DType::MXFP8 {
            return Err(SynaptixError::Unsupported("cuda kv_quant mxfp8 dev: dst must be MXFP8"));
        }
        if sc_lo.dtype() != DType::U8 {
            return Err(SynaptixError::Unsupported("cuda kv_quant mxfp8 dev: scale must be U8"));
        }
        if src_lo.dtype() != DType::BF16 && src_lo.dtype() != DType::F16 {
            return Err(SynaptixError::Unsupported("cuda kv_quant mxfp8 dev: src must be BF16/F16"));
        }
        if sp_lo.dtype() != DType::U32 {
            return Err(SynaptixError::Unsupported("cuda kv_quant mxfp8 dev: seq_pos must be U32"));
        }
        if dst_lo.dims().len() != 4 || src_lo.dims().len() != 4 || sc_lo.dims().len() != 4 {
            return Err(SynaptixError::Unsupported("cuda kv_quant mxfp8 dev: ranks [4,4,4]"));
        }
        if !dst_lo.is_contiguous() || !src_lo.is_contiguous() || !sc_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let (b, nkv, max_seq, hd) = (
            dst_lo.dims()[0], dst_lo.dims()[1], dst_lo.dims()[2], dst_lo.dims()[3],
        );
        let (sb, snkv, t_new, shd) = (
            src_lo.dims()[0], src_lo.dims()[1], src_lo.dims()[2], src_lo.dims()[3],
        );
        if hd % 32 != 0 {
            return Err(SynaptixError::Unsupported("cuda kv_quant mxfp8 dev: hd % 32 != 0"));
        }
        let nb = hd / 32;
        if sb != b || snkv != nkv || shd != hd {
            return Err(SynaptixError::Unsupported("cuda kv_quant mxfp8 dev: src/dst shape"));
        }
        if sc_lo.dims() != [b, nkv, max_seq, nb] {
            return Err(SynaptixError::Unsupported("cuda kv_quant mxfp8 dev: scale shape"));
        }
        let cuda = dst_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda kv_quant mxfp8 dev: dst non-cuda"))?;
        let ctx = cuda.device().clone();
        let ord = cuda.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::ops::kv::mxfp8::MxFp8KvKernels::for_context(&ctx)?;
        let sp_buf = sp_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda kv_quant mxfp8 dev: seq_pos non-cuda"))?;
        let sp_off = sp_lo.byte_offset();
        let sp_view = unsafe {
            sp_buf
                .slice()
                .slice(sp_off..sp_off + 4)
                .transmute::<u32>(1)
                .ok_or_else(|| SynaptixError::Cuda("kv_quant mxfp8 dev: transmute seq_pos".into()))?
        };
        let src_buf = src_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda kv_quant mxfp8 dev: src non-cuda"))?;
        let dst_buf = dst_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda kv_quant mxfp8 dev: dst non-cuda"))?;
        let sc_buf = sc_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda kv_quant mxfp8 dev: scale non-cuda"))?;
        crate::ops::kv::mxfp8::quant_append_mxfp8_u8_dev(
            &kernels,
            &stream,
            src_buf.slice(),
            src_lo.byte_offset(),
            dst_buf.slice_mut(),
            dst_lo.byte_offset(),
            sc_buf.slice_mut(),
            sc_lo.byte_offset(),
            b as u32,
            nkv as u32,
            t_new as u32,
            hd as u32,
            max_seq as u32,
            &sp_view,
            src_lo.dtype(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn flash_attention_mxfp8kv_dev_impl(
        &self,
        q: (&Storage, &Layout),
        k: (&Storage, &Layout),
        v: (&Storage, &Layout),
        k_scale: (&Storage, &Layout),
        v_scale: (&Storage, &Layout),
        t_cache: (&Storage, &Layout),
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
        let (tc_st, tc_lo) = t_cache;
        let (out_st, _out_lo) = out;
        let q_dtype = q_lo.dtype();
        if !q_dtype.is_float() {
            return Err(SynaptixError::Unsupported("cuda flash mxfp8 dev: q must be float"));
        }
        if k_lo.dtype() != DType::MXFP8 || v_lo.dtype() != DType::MXFP8 {
            return Err(SynaptixError::Unsupported("cuda flash mxfp8 dev: k/v must be MXFP8"));
        }
        if ks_lo.dtype() != DType::U8 || vs_lo.dtype() != DType::U8 {
            return Err(SynaptixError::Unsupported("cuda flash mxfp8 dev: scales must be U8"));
        }
        if tc_lo.dtype() != DType::U32 {
            return Err(SynaptixError::Unsupported("cuda flash mxfp8 dev: t_cache must be U32"));
        }
        if q_lo.dims().len() != 4 || k_lo.dims().len() != 4 || v_lo.dims().len() != 4 {
            return Err(SynaptixError::Unsupported("cuda flash mxfp8 dev: rank-4 [B,H,T,D]"));
        }
        let b = q_lo.dims()[0];
        let nh = q_lo.dims()[1];
        let t_q = q_lo.dims()[2];
        let d = q_lo.dims()[3];
        let nkv = k_lo.dims()[1];
        if k_lo.dims()[0] != b || k_lo.dims()[3] != d || v_lo.dims() != k_lo.dims() {
            return Err(SynaptixError::Unsupported("cuda flash mxfp8 dev: k/v shape"));
        }
        if nkv == 0 || nh % nkv != 0 || d == 0 || d > 1024 || d % 32 != 0 {
            return Err(SynaptixError::Unsupported("cuda flash mxfp8 dev: GQA/D/%32"));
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
            if hd_i > 0 && s[3] == 1 && s[2] == hd_i && s[1] > 0 && s[1] % hd_i == 0 && s[0] == nkv_i * s[1] {
                Some((s[1] / hd_i) as u32)
            } else {
                None
            }
        };
        let t_stride = derive_tstride(k_lo).ok_or(SynaptixError::NonContiguous)?;
        if derive_tstride(v_lo) != Some(t_stride) {
            return Err(SynaptixError::Unsupported("cuda flash mxfp8 dev: k/v t_stride mismatch"));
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
            return Err(SynaptixError::Unsupported("cuda flash mxfp8 dev: scale layout/t_stride"));
        }
        let rows = (b * nh * t_q) as u32;
        let split_k = {
            let occ = (128 / rows.max(1)).max(1);
            let long = t_stride.div_ceil(2048);
            occ.max(long).clamp(1, 32)
        };
        let ctx = q_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda flash mxfp8 dev: q non-cuda"))?
            .device()
            .clone();
        let ord = q_st.as_cuda().ok_or(SynaptixError::Unsupported("cuda: вход не на CUDA"))?.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let tc_buf = tc_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda flash mxfp8 dev: t_cache non-cuda"))?;
        let tc_off = tc_lo.byte_offset();
        let tc_view = unsafe {
            tc_buf
                .slice()
                .slice(tc_off..tc_off + 4)
                .transmute::<u32>(1)
                .ok_or_else(|| SynaptixError::Cuda("flash mxfp8 dev: transmute t_cache".into()))?
        };
        let q_buf = q_st.as_cuda().ok_or(SynaptixError::Unsupported("cuda: вход не на CUDA"))?;
        let k_buf = k_st.as_cuda().ok_or(SynaptixError::Unsupported("cuda: вход не на CUDA"))?;
        let v_buf = v_st.as_cuda().ok_or(SynaptixError::Unsupported("cuda: вход не на CUDA"))?;
        let ks_buf = ks_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda flash mxfp8 dev: k_scale non-cuda"))?;
        let vs_buf = vs_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda flash mxfp8 dev: v_scale non-cuda"))?;
        let out_buf = out_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda flash mxfp8 dev: out non-cuda"))?;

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
                return crate::ops::attention::decode::mxfp8_v2::flash_decode_mxfp8_v2_u8_dev(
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
                    &tc_view,
                    d as u32,
                    scale,
                    causal,
                    t_stride,
                    q_dtype,
                );
            }
        }
        let kernels = crate::ops::attention::decode::dense::FlashDecodeKernels::for_context(&ctx)?;
        crate::ops::attention::decode::dense::flash_decode_mxfp8_u8_dev(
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
            &tc_view,
            d as u32,
            scale,
            causal,
            split_k,
            t_stride,
            q_dtype,
        )
    }

    pub(super) fn kv_append_quant_mxfp8_impl(
        &self,
        dst: (&mut Storage, &Layout),
        scale_dst: (&mut Storage, &Layout),
        src: (&Storage, &Layout),
        seq_pos: usize,
        _stream: &Stream,
    ) -> Result<()> {
        let (dst_st, dst_lo) = dst;
        let (sc_st, sc_lo) = scale_dst;
        let (src_st, src_lo) = src;
        if dst_lo.dtype() != DType::MXFP8 {
            return Err(SynaptixError::Unsupported("cuda kv_quant mxfp8: dst must be MXFP8"));
        }
        if sc_lo.dtype() != DType::U8 {
            return Err(SynaptixError::Unsupported("cuda kv_quant mxfp8: scale must be U8"));
        }
        if src_lo.dtype() != DType::BF16 && src_lo.dtype() != DType::F16 {
            return Err(SynaptixError::Unsupported("cuda kv_quant mxfp8: src must be BF16/F16"));
        }
        if dst_lo.dims().len() != 4 || src_lo.dims().len() != 4 || sc_lo.dims().len() != 4 {
            return Err(SynaptixError::Unsupported("cuda kv_quant mxfp8: ranks [4,4,4]"));
        }
        if !dst_lo.is_contiguous() || !src_lo.is_contiguous() || !sc_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let (b, nkv, max_seq, hd) = (
            dst_lo.dims()[0],
            dst_lo.dims()[1],
            dst_lo.dims()[2],
            dst_lo.dims()[3],
        );
        let (sb, snkv, t_new, shd) = (
            src_lo.dims()[0],
            src_lo.dims()[1],
            src_lo.dims()[2],
            src_lo.dims()[3],
        );
        if hd % 32 != 0 {
            return Err(SynaptixError::Unsupported("cuda kv_quant mxfp8: hd % 32 != 0"));
        }
        let nb = hd / 32;
        if sb != b || snkv != nkv || shd != hd {
            return Err(SynaptixError::Unsupported("cuda kv_quant mxfp8: src/dst shape mismatch"));
        }
        if sc_lo.dims() != [b, nkv, max_seq, nb] {
            return Err(SynaptixError::Unsupported("cuda kv_quant mxfp8: scale shape"));
        }
        if seq_pos + t_new > max_seq {
            return Err(SynaptixError::Other(format!(
                "cuda kv_quant mxfp8: seq_pos {seq_pos} + t_new {t_new} > max_seq {max_seq}"
            )));
        }
        let cuda = dst_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda kv_quant mxfp8: dst non-cuda"))?;
        let ctx = cuda.device().clone();
        let ord = cuda.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::ops::kv::mxfp8::MxFp8KvKernels::for_context(&ctx)?;
        let src_buf = src_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda kv_quant mxfp8: src non-cuda"))?;
        let dst_buf = dst_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda kv_quant mxfp8: dst non-cuda"))?;
        let sc_buf = sc_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda kv_quant mxfp8: scale non-cuda"))?;
        crate::ops::kv::mxfp8::quant_append_mxfp8_u8(
            &kernels,
            &stream,
            src_buf.slice(),
            src_lo.byte_offset(),
            dst_buf.slice_mut(),
            dst_lo.byte_offset(),
            sc_buf.slice_mut(),
            sc_lo.byte_offset(),
            b as u32,
            nkv as u32,
            t_new as u32,
            hd as u32,
            max_seq as u32,
            seq_pos as u32,
            src_lo.dtype(),
        )
    }

    pub(super) fn kv_append_quant_nvfp4_impl(
        &self,
        dst: (&mut Storage, &Layout),
        scale_dst: (&mut Storage, &Layout),
        src: (&Storage, &Layout),
        seq_pos: usize,
        _stream: &Stream,
    ) -> Result<()> {
        let (dst_st, dst_lo) = dst;
        let (sc_st, sc_lo) = scale_dst;
        let (src_st, src_lo) = src;
        if dst_lo.dtype() != DType::U8 || sc_lo.dtype() != DType::U8 {
            return Err(SynaptixError::Unsupported("cuda kv_quant nvfp4: dst/scale must be U8"));
        }
        if !matches!(src_lo.dtype(), DType::BF16 | DType::F16) {
            return Err(SynaptixError::Unsupported("cuda kv_quant nvfp4: src must be BF16/F16"));
        }
        if dst_lo.dims().len() != 4 || src_lo.dims().len() != 4 || sc_lo.dims().len() != 4 {
            return Err(SynaptixError::Unsupported("cuda kv_quant nvfp4: ranks [4,4,4]"));
        }
        if !dst_lo.is_contiguous() || !src_lo.is_contiguous() || !sc_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let (b, nkv, max_seq, half_hd) = (
            dst_lo.dims()[0],
            dst_lo.dims()[1],
            dst_lo.dims()[2],
            dst_lo.dims()[3],
        );
        let (sb, snkv, t_new, hd) = (
            src_lo.dims()[0],
            src_lo.dims()[1],
            src_lo.dims()[2],
            src_lo.dims()[3],
        );
        if hd % 32 != 0 || half_hd != hd / 2 || sb != b || snkv != nkv || sc_lo.dims() != [b, nkv, max_seq, hd / 16] {
            return Err(SynaptixError::Unsupported("cuda kv_quant nvfp4: shape mismatch"));
        }
        if seq_pos + t_new > max_seq {
            return Err(SynaptixError::Other(format!(
                "cuda kv_quant nvfp4: seq_pos {seq_pos} + t_new {t_new} > max_seq {max_seq}"
            )));
        }
        let cuda = dst_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda kv_quant nvfp4: dst non-cuda"))?;
        let ctx = cuda.device().clone();
        let ord = cuda.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::ops::kv::nvfp4::Nvfp4KvKernels::for_context(&ctx)?;
        let src_buf = src_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda kv_quant nvfp4: src non-cuda"))?;
        let dst_buf = dst_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda kv_quant nvfp4: dst non-cuda"))?;
        let sc_buf = sc_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda kv_quant nvfp4: scale non-cuda"))?;
        crate::ops::kv::nvfp4::quant_append_nvfp4_u8(
            &kernels,
            &stream,
            src_buf.slice(),
            src_lo.byte_offset(),
            dst_buf.slice_mut(),
            dst_lo.byte_offset(),
            sc_buf.slice_mut(),
            sc_lo.byte_offset(),
            b as u32,
            nkv as u32,
            t_new as u32,
            hd as u32,
            max_seq as u32,
            seq_pos as u32,
            src_lo.dtype(),
        )
    }

    pub(super) fn kv_append_quant_nvfp4_dev_impl(
        &self,
        dst: (&mut Storage, &Layout),
        scale_dst: (&mut Storage, &Layout),
        src: (&Storage, &Layout),
        seq_pos: (&Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        let (dst_st, dst_lo) = dst;
        let (sc_st, sc_lo) = scale_dst;
        let (src_st, src_lo) = src;
        let (sp_st, sp_lo) = seq_pos;
        if dst_lo.dtype() != DType::U8 || sc_lo.dtype() != DType::U8 {
            return Err(SynaptixError::Unsupported("cuda kv_quant nvfp4 dev: dst/scale must be U8"));
        }
        if !matches!(src_lo.dtype(), DType::BF16 | DType::F16) || sp_lo.dtype() != DType::U32 {
            return Err(SynaptixError::Unsupported("cuda kv_quant nvfp4 dev: src/seq_pos dtype"));
        }
        if dst_lo.dims().len() != 4 || src_lo.dims().len() != 4 || sc_lo.dims().len() != 4 {
            return Err(SynaptixError::Unsupported("cuda kv_quant nvfp4 dev: ranks [4,4,4]"));
        }
        if !dst_lo.is_contiguous() || !src_lo.is_contiguous() || !sc_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let (b, nkv, max_seq, half_hd) = (
            dst_lo.dims()[0],
            dst_lo.dims()[1],
            dst_lo.dims()[2],
            dst_lo.dims()[3],
        );
        let (sb, snkv, t_new, hd) = (
            src_lo.dims()[0],
            src_lo.dims()[1],
            src_lo.dims()[2],
            src_lo.dims()[3],
        );
        if hd % 32 != 0 || half_hd != hd / 2 || sb != b || snkv != nkv || sc_lo.dims() != [b, nkv, max_seq, hd / 16] {
            return Err(SynaptixError::Unsupported("cuda kv_quant nvfp4 dev: shape mismatch"));
        }
        let cuda = dst_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda kv_quant nvfp4 dev: dst non-cuda"))?;
        let ctx = cuda.device().clone();
        let ord = cuda.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::ops::kv::nvfp4::Nvfp4KvKernels::for_context(&ctx)?;
        let sp_buf = sp_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda kv_quant nvfp4 dev: seq_pos non-cuda"))?;
        let sp_off = sp_lo.byte_offset();
        let sp_view = unsafe {
            sp_buf
                .slice()
                .slice(sp_off..sp_off + 4)
                .transmute::<u32>(1)
                .ok_or_else(|| SynaptixError::Cuda("kv_quant nvfp4 dev: transmute seq_pos".into()))?
        };
        let src_buf = src_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda kv_quant nvfp4 dev: src non-cuda"))?;
        let dst_buf = dst_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda kv_quant nvfp4 dev: dst non-cuda"))?;
        let sc_buf = sc_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda kv_quant nvfp4 dev: scale non-cuda"))?;
        crate::ops::kv::nvfp4::quant_append_nvfp4_u8_dev(
            &kernels,
            &stream,
            src_buf.slice(),
            src_lo.byte_offset(),
            dst_buf.slice_mut(),
            dst_lo.byte_offset(),
            sc_buf.slice_mut(),
            sc_lo.byte_offset(),
            b as u32,
            nkv as u32,
            t_new as u32,
            hd as u32,
            max_seq as u32,
            &sp_view,
            src_lo.dtype(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn flash_attention_nvfp4kv_dev_impl(
        &self,
        q: (&Storage, &Layout),
        k: (&Storage, &Layout),
        v: (&Storage, &Layout),
        k_scale: (&Storage, &Layout),
        v_scale: (&Storage, &Layout),
        t_cache: (&Storage, &Layout),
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
        let (tc_st, tc_lo) = t_cache;
        let (out_st, _out_lo) = out;
        let q_dtype = q_lo.dtype();
        let f16 = match q_dtype {
            DType::F16 => true,
            DType::BF16 => false,
            _ => return Err(SynaptixError::Unsupported("cuda flash nvfp4 dev: q must be BF16/F16")),
        };
        if k_lo.dtype() != DType::U8 || v_lo.dtype() != DType::U8 || ks_lo.dtype() != DType::U8 || vs_lo.dtype() != DType::U8 {
            return Err(SynaptixError::Unsupported("cuda flash nvfp4 dev: k/v/scales must be U8"));
        }
        if tc_lo.dtype() != DType::U32 || !causal {
            return Err(SynaptixError::Unsupported("cuda flash nvfp4 dev: t_cache U32 & causal"));
        }
        if q_lo.dims().len() != 4 || k_lo.dims().len() != 4 || v_lo.dims() != k_lo.dims() {
            return Err(SynaptixError::Unsupported("cuda flash nvfp4 dev: rank-4"));
        }
        let (b, nh, t_q, d) = (q_lo.dims()[0], q_lo.dims()[1], q_lo.dims()[2], q_lo.dims()[3]);
        let (nkv, cap, half_d) = (k_lo.dims()[1], k_lo.dims()[2], k_lo.dims()[3]);
        if b != 1 || t_q != 1 || d != 128 || half_d != 64 || k_lo.dims()[0] != 1 || nkv == 0 || nh % nkv != 0 {
            return Err(SynaptixError::Unsupported("cuda flash nvfp4 dev: B=1, Tq=1, hd=128"));
        }
        if ks_lo.dims() != [1, nkv, cap, 8] || vs_lo.dims() != [1, nkv, cap, 8] {
            return Err(SynaptixError::Unsupported("cuda flash nvfp4 dev: scale shape"));
        }
        if !q_lo.is_contiguous() || !k_lo.is_contiguous() || !v_lo.is_contiguous() || !ks_lo.is_contiguous() || !vs_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let (ctx, stream) = ctx_stream_of(q_st, "flash_nvfp4kv_dev")?;
        let kk = crate::ops::attention::decode::gqa::FlashDecodeGqaKernels::for_context(&ctx)?;
        let nrep = nh / nkv;
        if !kk.supports(d as u32, nrep as u32, 2) {
            return Err(SynaptixError::Unsupported("cuda flash nvfp4 dev: nrep not supported"));
        }
        let splits = 64usize;
        let s_part = synaptix_core::tensor::decode_fused::dec_flash_gqa_partials(nrep, splits);
        let dev = q_st.device();
        let pm = self.alloc_uninit(nh * s_part * 4, dev)?;
        let pl = self.alloc_uninit(nh * s_part * 4, dev)?;
        let pa = self.alloc_uninit(nh * s_part * d * 4, dev)?;
        crate::ops::attention::decode::gqa::flash_decode_gqa(
            &kk,
            &stream,
            f16,
            dptr(q_st, q_lo.byte_offset(), "flash_nvfp4kv_dev: q")?,
            dptr(k_st, k_lo.byte_offset(), "flash_nvfp4kv_dev: k")?,
            dptr(v_st, v_lo.byte_offset(), "flash_nvfp4kv_dev: v")?,
            dptr(ks_st, ks_lo.byte_offset(), "flash_nvfp4kv_dev: ks")?,
            dptr(vs_st, vs_lo.byte_offset(), "flash_nvfp4kv_dev: vs")?,
            2,
            dptr(tc_st, tc_lo.byte_offset(), "flash_nvfp4kv_dev: tc")?,
            scale,
            0,
            cap as u32,
            nh as u32,
            nkv as u32,
            d as u32,
            splits as u32,
            dptr(&pm, 0, "flash_nvfp4kv_dev: pm")?,
            dptr(&pl, 0, "flash_nvfp4kv_dev: pl")?,
            dptr(&pa, 0, "flash_nvfp4kv_dev: pa")?,
            0,
            0,
            dptr(out_st, 0, "flash_nvfp4kv_dev: out")?,
            0,
            0,
        )
    }

}
