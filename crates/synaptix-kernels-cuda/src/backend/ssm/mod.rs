use synaptix_core::backend::Backend;
use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};
use synaptix_core::stream::Stream;
use synaptix_core::tensor::layout::Layout;
use synaptix_core::tensor::storage::Storage;
use super::*;

impl CudaBackend {

    pub(super) fn dwconv1d_impl(
        &self,
        input: (&Storage, &Layout),
        weight: (&Storage, &Layout),
        bias: Option<(&Storage, &Layout)>,
        out: (&mut Storage, &Layout),
        stride: usize,
        padding: usize,
        transpose: bool,
        _stream: &Stream,
    ) -> Result<()> {
        let ctx = input
            .0
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("dwconv1d: input non-cuda"))?
            .device()
            .clone();
        let kernels = crate::ops::conv::d1::dw::Dwconv1dKernels::for_context(&ctx)?;
        crate::ops::conv::d1::dw::run_dwconv1d(&kernels, input, weight, bias, out, stride, padding, transpose)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn linear_attn_decode_step_impl(
        &self,
        qkv: (&Storage, &Layout),
        conv_w: (&Storage, &Layout),
        a: (&Storage, &Layout),
        b: (&Storage, &Layout),
        dt_bias: (&Storage, &Layout),
        a_log: (&Storage, &Layout),
        z: (&Storage, &Layout),
        norm_w: (&Storage, &Layout),
        conv_state: (&mut Storage, &Layout),
        ssm_state: (&mut Storage, &Layout),
        out: (&mut Storage, &Layout),
        num_k: usize,
        num_v: usize,
        dk: usize,
        dv: usize,
        conv_kernel: usize,
        q_scale: f32,
        eps: f32,
        gate_sigmoid: bool,
        _stream: &Stream,
    ) -> Result<()> {
        let act_dt = qkv.1.dtype();
        if !matches!(act_dt, DType::F16 | DType::BF16) {
            return Err(SynaptixError::Cuda(format!(
                "linear_attn_decode_step: qkv must be F16 or BF16, got {act_dt:?}"
            )));
        }
        for (st, name, want) in [
            (qkv.1, "qkv", act_dt),
            (conv_w.1, "conv_w", act_dt),
            (a.1, "a", act_dt),
            (b.1, "b", act_dt),
            (dt_bias.1, "dt_bias", DType::F32),
            (a_log.1, "a_log", DType::F32),
            (z.1, "z", act_dt),
            (norm_w.1, "norm_w", act_dt),
            (conv_state.1, "conv_state", act_dt),
            (ssm_state.1, "ssm_state", DType::F32),
            (out.1, "out", act_dt),
        ] {
            if st.dtype() != want {
                return Err(SynaptixError::Cuda(format!(
                    "linear_attn_decode_step: {name} must be {want:?}, got {:?}",
                    st.dtype()
                )));
            }
        }
        let qkv_buf = qkv
            .0
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("linear_decode: qkv non-cuda"))?;
        let conv_w_buf = conv_w
            .0
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("linear_decode: conv_w non-cuda"))?;
        let a_buf =
            a.0.as_cuda()
                .ok_or(SynaptixError::Unsupported("linear_decode: a non-cuda"))?;
        let b_buf =
            b.0.as_cuda()
                .ok_or(SynaptixError::Unsupported("linear_decode: b non-cuda"))?;
        let dt_buf = dt_bias.0.as_cuda().ok_or(SynaptixError::Unsupported(
            "linear_decode: dt_bias non-cuda",
        ))?;
        let al_buf = a_log
            .0
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("linear_decode: a_log non-cuda"))?;
        let z_buf =
            z.0.as_cuda()
                .ok_or(SynaptixError::Unsupported("linear_decode: z non-cuda"))?;
        let nw_buf = norm_w
            .0
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("linear_decode: norm_w non-cuda"))?;
        let ctx = qkv_buf.device().clone();
        let ord = qkv_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let conv_kernels = crate::ops::conv::d1::causal::CausalConv1dKernels::for_context(&ctx)?;
        let prep_kernels =
            crate::ops::attention::linear::raw::LinearAttnRawKernels::for_context(&ctx)?;
        let gdr_kernels = crate::ops::attention::linear::gated_delta_rule::GatedDeltaRuleKernels::for_context(&ctx)?;
        let (qkv_off, cw_off, a_off, b_off, dt_off, al_off, z_off, nw_off) = (
            qkv.1.byte_offset(),
            conv_w.1.byte_offset(),
            a.1.byte_offset(),
            b.1.byte_offset(),
            dt_bias.1.byte_offset(),
            a_log.1.byte_offset(),
            z.1.byte_offset(),
            norm_w.1.byte_offset(),
        );
        let (cs_off, ss_off, out_off) = (
            conv_state.1.byte_offset(),
            ssm_state.1.byte_offset(),
            out.1.byte_offset(),
        );
        let cs_buf = conv_state
            .0
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported(
                "linear_decode: conv_state non-cuda",
            ))?;
        let ss_buf = ssm_state.0.as_cuda_mut().ok_or(SynaptixError::Unsupported(
            "linear_decode: ssm_state non-cuda",
        ))?;
        let out_buf = out
            .0
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("linear_decode: out non-cuda"))?;
        crate::ops::attention::linear::decode::linear_attn_decode_step_u8_dev(
            &conv_kernels,
            &prep_kernels,
            &gdr_kernels,
            &stream,
            (qkv_buf.slice(), qkv_off),
            (conv_w_buf.slice(), cw_off),
            (a_buf.slice(), a_off),
            (b_buf.slice(), b_off),
            (dt_buf.slice(), dt_off),
            (al_buf.slice(), al_off),
            (z_buf.slice(), z_off),
            (nw_buf.slice(), nw_off),
            cs_buf.slice_mut(),
            cs_off,
            ss_buf.slice_mut(),
            ss_off,
            out_buf.slice_mut(),
            out_off,
            num_k as u32,
            num_v as u32,
            dk as u32,
            dv as u32,
            conv_kernel as u32,
            q_scale,
            eps,
            gate_sigmoid,
            act_dt == DType::BF16,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn linear_attn_verify_steps_impl(
        &self,
        all_in: (&Storage, &Layout),
        conv_w: (&Storage, &Layout),
        dt_bias: (&Storage, &Layout),
        a_log: (&Storage, &Layout),
        norm_w: (&Storage, &Layout),
        conv_state: (&mut Storage, &Layout),
        ssm_state: (&mut Storage, &Layout),
        snap_conv: (&mut Storage, &Layout),
        snap_ssm: (&mut Storage, &Layout),
        out: (&mut Storage, &Layout),
        s_steps: usize,
        num_k: usize,
        num_v: usize,
        dk: usize,
        dv: usize,
        conv_kernel: usize,
        q_scale: f32,
        eps: f32,
        gate_sigmoid: bool,
        _stream: &Stream,
    ) -> Result<()> {
        let act_dt = all_in.1.dtype();
        if !matches!(act_dt, DType::F16 | DType::BF16) {
            return Err(SynaptixError::Unsupported("linear_verify: dtype"));
        }
        let all_buf = all_in.0.as_cuda().ok_or(SynaptixError::Unsupported("linear_verify: all"))?;
        let cw_buf = conv_w.0.as_cuda().ok_or(SynaptixError::Unsupported("linear_verify: cw"))?;
        let dt_buf = dt_bias.0.as_cuda().ok_or(SynaptixError::Unsupported("linear_verify: dt"))?;
        let al_buf = a_log.0.as_cuda().ok_or(SynaptixError::Unsupported("linear_verify: al"))?;
        let nw_buf = norm_w.0.as_cuda().ok_or(SynaptixError::Unsupported("linear_verify: nw"))?;
        let ctx = all_buf.device().clone();
        let ord = all_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let gdr_kernels =
            crate::ops::attention::linear::gated_delta_rule::GatedDeltaRuleKernels::for_context(&ctx)?;
        let cs_buf = conv_state.0.as_cuda_mut().ok_or(SynaptixError::Unsupported("linear_verify: cs"))?;
        let ss_buf = ssm_state.0.as_cuda_mut().ok_or(SynaptixError::Unsupported("linear_verify: ss"))?;
        let sc_buf = snap_conv.0.as_cuda_mut().ok_or(SynaptixError::Unsupported("linear_verify: sc"))?;
        let sss_buf = snap_ssm.0.as_cuda_mut().ok_or(SynaptixError::Unsupported("linear_verify: sss"))?;
        let out_buf = out.0.as_cuda_mut().ok_or(SynaptixError::Unsupported("linear_verify: out"))?;
        crate::ops::attention::linear::decode::linear_attn_verify_steps_u8_dev(
            &gdr_kernels,
            &stream,
            (all_buf.slice(), all_in.1.byte_offset()),
            (cw_buf.slice(), conv_w.1.byte_offset()),
            (dt_buf.slice(), dt_bias.1.byte_offset()),
            (al_buf.slice(), a_log.1.byte_offset()),
            (nw_buf.slice(), norm_w.1.byte_offset()),
            cs_buf.slice_mut(),
            conv_state.1.byte_offset(),
            ss_buf.slice_mut(),
            ssm_state.1.byte_offset(),
            sc_buf.slice_mut(),
            snap_conv.1.byte_offset(),
            sss_buf.slice_mut(),
            snap_ssm.1.byte_offset(),
            out_buf.slice_mut(),
            out.1.byte_offset(),
            s_steps as u32,
            num_k as u32,
            num_v as u32,
            dk as u32,
            dv as u32,
            conv_kernel as u32,
            q_scale,
            eps,
            gate_sigmoid,
            act_dt == DType::BF16,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn linear_attn_chunk_prefill_impl(
        &self,
        qkv: (&Storage, &Layout),
        conv_w: (&Storage, &Layout),
        a: (&Storage, &Layout),
        b: (&Storage, &Layout),
        dt_bias: (&Storage, &Layout),
        a_log: (&Storage, &Layout),
        conv_state: (&mut Storage, &Layout),
        ssm_state: (&mut Storage, &Layout),
        out: (&mut Storage, &Layout),
        num_k: usize,
        num_v: usize,
        hk: usize,
        hv: usize,
        conv_kernel: usize,
        t_in: usize,
        t_pad: usize,
        chunk_size: usize,
        q_scale: f32,
        silu: bool,
        _stream: &Stream,
    ) -> Result<()> {
        let compute = qkv.1.dtype();
        if !matches!(compute, DType::F32 | DType::F16 | DType::BF16) {
            return Err(SynaptixError::Cuda(format!(
                "linear_attn_chunk_prefill: qkv dtype {compute:?} not supported (F32/F16/BF16)"
            )));
        }
        for (st, name, want) in [
            (qkv.1, "qkv", compute),
            (conv_w.1, "conv_w", compute),
            (conv_state.1, "conv_state", compute),
            (a.1, "a", DType::F16),
            (b.1, "b", DType::F16),
            (dt_bias.1, "dt_bias", DType::F32),
            (a_log.1, "a_log", DType::F32),
            (ssm_state.1, "ssm_state", DType::F32),
            (out.1, "out", DType::F32),
        ] {
            if st.dtype() != want {
                return Err(SynaptixError::Cuda(format!(
                    "linear_attn_chunk_prefill: {name} must be {want:?}, got {:?}",
                    st.dtype()
                )));
            }
        }
        let qkv_buf = qkv
            .0
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("linear_prefill: qkv non-cuda"))?;
        let conv_w_buf = conv_w.0.as_cuda().ok_or(SynaptixError::Unsupported(
            "linear_prefill: conv_w non-cuda",
        ))?;
        let a_buf =
            a.0.as_cuda()
                .ok_or(SynaptixError::Unsupported("linear_prefill: a non-cuda"))?;
        let b_buf =
            b.0.as_cuda()
                .ok_or(SynaptixError::Unsupported("linear_prefill: b non-cuda"))?;
        let dt_buf = dt_bias.0.as_cuda().ok_or(SynaptixError::Unsupported(
            "linear_prefill: dt_bias non-cuda",
        ))?;
        let al_buf = a_log
            .0
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("linear_prefill: a_log non-cuda"))?;
        let ctx = qkv_buf.device().clone();
        let ord = qkv_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let conv_kernels = crate::ops::conv::d1::causal::CausalConv1dKernels::for_context(&ctx)?;
        let prep_kernels =
            crate::ops::attention::linear::raw::LinearAttnRawKernels::for_context(&ctx)?;
        let cfk = crate::ops::attention::linear::chunk_fla::ChunkFlaKernels::for_context(&ctx)?;
        let csk = crate::ops::attention::linear::chunk_scan::ChunkScanKernels::for_context(&ctx)?;
        let (qkv_off, cw_off, a_off, b_off, dt_off, al_off) = (
            qkv.1.byte_offset(),
            conv_w.1.byte_offset(),
            a.1.byte_offset(),
            b.1.byte_offset(),
            dt_bias.1.byte_offset(),
            a_log.1.byte_offset(),
        );
        let (cs_off, ss_off, out_off) = (
            conv_state.1.byte_offset(),
            ssm_state.1.byte_offset(),
            out.1.byte_offset(),
        );
        let cs_buf = conv_state
            .0
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported(
                "linear_prefill: conv_state non-cuda",
            ))?;
        let ss_buf = ssm_state.0.as_cuda_mut().ok_or(SynaptixError::Unsupported(
            "linear_prefill: ssm_state non-cuda",
        ))?;
        let out_buf = out
            .0
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("linear_prefill: out non-cuda"))?;
        crate::ops::attention::linear::prefill::linear_attn_chunk_prefill_u8_dev(
            &conv_kernels,
            &prep_kernels,
            &cfk,
            &csk,
            &stream,
            (qkv_buf.slice(), qkv_off),
            (conv_w_buf.slice(), cw_off),
            (a_buf.slice(), a_off),
            (b_buf.slice(), b_off),
            (dt_buf.slice(), dt_off),
            (al_buf.slice(), al_off),
            cs_buf.slice_mut(),
            cs_off,
            ss_buf.slice_mut(),
            ss_off,
            out_buf.slice_mut(),
            out_off,
            compute,
            num_k as u32,
            num_v as u32,
            hk as u32,
            hv as u32,
            conv_kernel as u32,
            t_in as u32,
            t_pad as u32,
            chunk_size as u32,
            q_scale,
            silu,
        )?;
        if !stream_is_capturing(&stream) {
            stream
                .synchronize()
                .map_err(|e| SynaptixError::Cuda(format!("linear_prefill sync: {e:?}")))?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn gated_delta_rule_prefill_impl(
        &self,
        q: (&Storage, &Layout),
        k: (&Storage, &Layout),
        v: (&Storage, &Layout),
        g: (&Storage, &Layout),
        beta: (&Storage, &Layout),
        ssm_state: (&mut Storage, &Layout),
        out: (&mut Storage, &Layout),
        q_scale: f32,
        bh: usize,
        t: usize,
        hk: usize,
        hv: usize,
        cs: usize,
        _stream: &Stream,
    ) -> Result<()> {
        for (st, name) in [
            (q.1, "q"),
            (k.1, "k"),
            (v.1, "v"),
            (g.1, "g"),
            (beta.1, "beta"),
            (ssm_state.1, "ssm_state"),
            (out.1, "out"),
        ] {
            if st.dtype() != DType::F32 {
                return Err(SynaptixError::Cuda(format!(
                    "gated_delta_rule_prefill: {name} must be F32, got {:?}",
                    st.dtype()
                )));
            }
        }
        let q_buf =
            q.0.as_cuda()
                .ok_or(SynaptixError::Unsupported("gdr_prefill: q non-cuda"))?;
        let ctx = q_buf.device().clone();
        let ord = q_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let cfk = crate::ops::attention::linear::chunk_fla::ChunkFlaKernels::for_context(&ctx)?;
        let csk = crate::ops::attention::linear::chunk_scan::ChunkScanKernels::for_context(&ctx)?;

        let (n_qk, n_v, n_g, n_state) = (bh * t * hk, bh * t * hv, bh * t, bh * hk * hv);

        let copy_in = |src: &Storage, n: usize| -> Result<cudarc::driver::CudaSlice<f32>> {
            let buf = src
                .as_cuda()
                .ok_or(SynaptixError::Unsupported("gdr_prefill: input non-cuda"))?;
            let src_v = buf.slice().as_view();
            let src_f = unsafe { src_v.transmute::<f32>(n) }.ok_or_else(|| {
                SynaptixError::Cuda("gdr_prefill: transmute f32 (in) fail".into())
            })?;
            let mut owned = stream
                .alloc_zeros::<f32>(n)
                .map_err(|e| SynaptixError::Cuda(format!("gdr_prefill alloc: {e:?}")))?;
            stream
                .memcpy_dtod(&src_f, &mut owned)
                .map_err(|e| SynaptixError::Cuda(format!("gdr_prefill memcpy in: {e:?}")))?;
            Ok(owned)
        };
        let q_o = copy_in(q.0, n_qk)?;
        let k_o = copy_in(k.0, n_qk)?;
        let v_o = copy_in(v.0, n_v)?;
        let g_o = copy_in(g.0, n_g)?;
        let b_o = copy_in(beta.0, n_g)?;
        let mut state_o = copy_in(&*ssm_state.0, n_state)?;
        let mut out_o = stream
            .alloc_zeros::<f32>(n_v)
            .map_err(|e| SynaptixError::Cuda(format!("gdr_prefill alloc out: {e:?}")))?;

        crate::ops::attention::linear::chunk_scan::chunk_gated_delta_rule(
            &cfk,
            &csk,
            &stream,
            &q_o,
            &k_o,
            &v_o,
            &g_o,
            &b_o,
            &mut state_o,
            &mut out_o,
            q_scale,
            bh as u32,
            t as u32,
            hk as u32,
            hv as u32,
            cs as u32,
        )?;

        {
            let buf = ssm_state.0.as_cuda_mut().ok_or(SynaptixError::Unsupported(
                "gdr_prefill: ssm_state non-cuda",
            ))?;
            let mut dv = buf.slice_mut().as_view_mut();
            let mut dst_f = unsafe { dv.transmute_mut::<f32>(n_state) }.ok_or_else(|| {
                SynaptixError::Cuda("gdr_prefill: transmute f32 (state out) fail".into())
            })?;
            stream
                .memcpy_dtod(&state_o, &mut dst_f)
                .map_err(|e| SynaptixError::Cuda(format!("gdr_prefill memcpy state out: {e:?}")))?;
        }
        {
            let buf = out
                .0
                .as_cuda_mut()
                .ok_or(SynaptixError::Unsupported("gdr_prefill: out non-cuda"))?;
            let mut dv = buf.slice_mut().as_view_mut();
            let mut dst_f = unsafe { dv.transmute_mut::<f32>(n_v) }.ok_or_else(|| {
                SynaptixError::Cuda("gdr_prefill: transmute f32 (out) fail".into())
            })?;
            stream
                .memcpy_dtod(&out_o, &mut dst_f)
                .map_err(|e| SynaptixError::Cuda(format!("gdr_prefill memcpy out: {e:?}")))?;
        }
        stream
            .synchronize()
            .map_err(|e| SynaptixError::Cuda(format!("gdr_prefill sync: {e:?}")))?;
        Ok(())
    }

}
