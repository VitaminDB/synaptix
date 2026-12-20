use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};
use synaptix_core::stream::Stream;
use synaptix_core::tensor::quant::QuantWeight;
use synaptix_core::tensor::storage::{CudaBuf, Storage};
use super::*;

impl CudaBackend {

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dec_attn_tail_impl(
        &self,
        dtype: DType,
        attn_out: &Storage,
        post_w: Option<&Storage>,
        hidden_in: &Storage,
        hidden_out: &mut Storage,
        outs: &mut [synaptix_core::backend::DecNormSpec<'_>],
        h: usize,
        eps_post: f32,
        eps: f32,
        _stream: &Stream,
    ) -> Result<()> {
        use synaptix_core::backend::DecNormOut;
        use crate::ops::decode::{self as ld, Nvfp4Out};
        let (ctx, stream) = ctx_stream_of(attn_out, "dec_attn_tail")?;
        let k = ld::LlmDecodeKernels::for_context(&ctx)?;
        let bf16 = match dtype {
            DType::BF16 => true,
            DType::F16 => false,
            _ => return Err(SynaptixError::Unsupported("dec_attn_tail: dtype F16|BF16")),
        };

        let mut a = Nvfp4Out::default();
        let mut b = Nvfp4Out::default();
        let (mut w_c, mut c_out) = (0u64, 0u64);
        if outs.len() > 3 {
            return Err(SynaptixError::Unsupported("dec_attn_tail: до трёх выходов"));
        }
        for (i, spec) in outs.iter_mut().enumerate() {
            let w = dptr(spec.weight, 0, "dec_attn_tail: вес")?;
            let slot = match &mut spec.out {
                DecNormOut::Bf16(o) => Nvfp4Out { w, bf16: dptr(o, 0, "dec_attn_tail: bf16-выход")?, ..Default::default() },
                DecNormOut::Nvfp4 { packed, scales } => Nvfp4Out {
                    w,
                    packed: dptr(packed, 0, "dec_attn_tail: packed")?,
                    scales: dptr(scales, 0, "dec_attn_tail: scales")?,
                    bf16: 0,
                    mx: false,
                    prescale_target: 0.0,
                    row_scale: 0,
                },
                DecNormOut::Nvfp4Prescale { packed, scales, row_scale, target } => Nvfp4Out {
                    w,
                    packed: dptr(packed, 0, "dec_attn_tail: packed")?,
                    scales: dptr(scales, 0, "dec_attn_tail: scales")?,
                    bf16: 0,
                    mx: false,
                    prescale_target: *target,
                    row_scale: dptr(row_scale, 0, "dec_attn_tail: row_scale")?,
                },
                DecNormOut::Mxfp8 { packed, scales } => Nvfp4Out {
                    w,
                    packed: dptr(packed, 0, "dec_attn_tail: mx packed")?,
                    scales: dptr(scales, 0, "dec_attn_tail: mx scales")?,
                    bf16: 0,
                    mx: true,
                    prescale_target: 0.0,
                    row_scale: 0,
                },
            };
            match i {
                0 => a = slot,
                1 => b = slot,
                _ => {
                    if slot.bf16 == 0 {
                        return Err(SynaptixError::Unsupported("dec_attn_tail: третий выход только bf16"));
                    }
                    w_c = slot.w;
                    c_out = slot.bf16;
                }
            }
        }
        ld::attn_tail(
            &k,
            &stream,
            bf16,
            dptr(attn_out, 0, "dec_attn_tail: attn_out")?,
            dptr_opt(post_w, "dec_attn_tail: post_w")?,
            dptr(hidden_in, 0, "dec_attn_tail: hidden_in")?,
            dptr(hidden_out, 0, "dec_attn_tail: hidden_out")?,
            a,
            b,
            w_c,
            c_out,
            h as u32,
            eps_post,
            eps,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dec_ffn_tail_impl(
        &self,
        dtype: DType,
        dense_out: &Storage,
        moe_acc: Option<&Storage>,
        gate_logit: Option<(&Storage, usize)>,
        hidden_in: &Storage,
        w_post_dense: Option<&Storage>,
        w_post_moe: Option<&Storage>,
        w_post_mlp: Option<&Storage>,
        layer_scalar: f32,
        hidden_out: &mut Storage,
        next_w: Option<&Storage>,
        next_bf16: Option<&mut Storage>,
        next_mx: Option<(&mut Storage, &mut Storage)>,
        h: usize,
        eps_post: f32,
        eps: f32,
        _stream: &Stream,
    ) -> Result<()> {
        use crate::ops::decode as ld;
        let (ctx, stream) = ctx_stream_of(dense_out, "dec_ffn_tail")?;
        let k = ld::LlmDecodeKernels::for_context(&ctx)?;
        let bf16 = match dtype {
            DType::BF16 => true,
            DType::F16 => false,
            _ => return Err(SynaptixError::Unsupported("dec_ffn_tail: dtype F16|BF16")),
        };
        let gate = match gate_logit {
            Some((st, off)) => dptr(st, off, "dec_ffn_tail: gate_logit")?,
            None => 0,
        };
        let (mxp, mxs) = match next_mx {
            Some((p, s)) => (dptr(p, 0, "dec_ffn_tail: mx packed")?, dptr(s, 0, "dec_ffn_tail: mx scales")?),
            None => (0, 0),
        };
        ld::ffn_tail(
            &k,
            &stream,
            bf16,
            dptr(dense_out, 0, "dec_ffn_tail: dense")?,
            dptr_opt(moe_acc, "dec_ffn_tail: moe_acc")?,
            gate,
            dptr(hidden_in, 0, "dec_ffn_tail: hidden_in")?,
            dptr_opt(w_post_dense, "dec_ffn_tail: post_dense")?,
            dptr_opt(w_post_moe, "dec_ffn_tail: post_moe")?,
            dptr_opt(w_post_mlp, "dec_ffn_tail: post_mlp")?,
            layer_scalar,
            dptr(hidden_out, 0, "dec_ffn_tail: hidden_out")?,
            dptr_opt(next_w, "dec_ffn_tail: next_w")?,
            match next_bf16 {
                Some(o) => dptr(o, 0, "dec_ffn_tail: next bf16")?,
                None => 0,
            },
            mxp,
            mxs,
            h as u32,
            eps_post,
            eps,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dec_geglu_quant_nvfp4_impl(
        &self,
        gate: (&Storage, usize),
        up: (&Storage, usize),
        stride: usize,
        dtype: DType,
        silu: bool,
        packed: &mut Storage,
        scales: &mut Storage,
        rows: usize,
        inter: usize,
        topk: Option<synaptix_core::backend::DecTopk<'_>>,
        _stream: &Stream,
    ) -> Result<()> {
        use crate::ops::decode::{self as ld, TopkArgs};
        require_quant_native(gate.0, DType::NVFP4, "dec_geglu_quant_nvfp4: карта без FP4 MMA")?;
        let (ctx, stream) = ctx_stream_of(gate.0, "dec_geglu_quant_nvfp4")?;
        let k = ld::LlmDecodeKernels::for_context(&ctx)?;
        let bf16 = match dtype {
            DType::BF16 => true,
            DType::F16 => false,
            _ => return Err(SynaptixError::Unsupported("dec_geglu_quant_nvfp4: dtype F16|BF16")),
        };
        let ta = match topk {
            Some(t) => TopkArgs {
                logits: dptr(t.logits, 0, "dec_geglu_quant_nvfp4: logits")?,
                pes: dptr_opt(t.pes, "dec_geglu_quant_nvfp4: pes")?,
                idx: dptr(t.idx, 0, "dec_geglu_quant_nvfp4: idx")?,
                w: dptr(t.w, 0, "dec_geglu_quant_nvfp4: w")?,
                acc_zero: dptr(t.acc, 0, "dec_geglu_quant_nvfp4: acc")?,
                e: t.e as u32,
                k: t.k as u32,
                h: t.h as u32,
            },
            None => TopkArgs::default(),
        };
        ld::geglu_quant_nvfp4(
            &k,
            &stream,
            bf16,
            silu,
            dptr(gate.0, gate.1, "dec_geglu_quant_nvfp4: gate")?,
            dptr(up.0, up.1, "dec_geglu_quant_nvfp4: up")?,
            stride as u64,
            dptr(packed, 0, "dec_geglu_quant_nvfp4: packed")?,
            dptr(scales, 0, "dec_geglu_quant_nvfp4: scales")?,
            rows as u32,
            inter as u32,
            ta,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dec_silu_mul_quant_nvfp4_prescale_impl(
        &self,
        gu: &Storage,
        dtype: DType,
        packed: &mut Storage,
        scales: &mut Storage,
        row_scale: &mut Storage,
        rows: usize,
        inter: usize,
        target: f32,
        _stream: &Stream,
    ) -> Result<()> {
        require_quant_native(gu, DType::NVFP4, "dec_silu_mul_quant_nvfp4_prescale: no FP4 MMA")?;
        let (ctx, stream) = ctx_stream_of(gu, "dec_silu_mul_quant_nvfp4_prescale")?;
        let qk = match dtype {
            DType::BF16 => crate::ops::quant::mxfp8::Nvfp4QuantKernels::for_context_bf16(&ctx)?,
            DType::F16 => crate::ops::quant::mxfp8::Nvfp4QuantKernels::for_context(&ctx)?,
            _ => return Err(SynaptixError::Unsupported("dec_silu_mul_quant_nvfp4_prescale: dtype")),
        };
        let gu_buf = gu.as_cuda().ok_or(SynaptixError::Unsupported("gu non-cuda"))?;
        let p_buf = packed.as_cuda_mut().ok_or(SynaptixError::Unsupported("packed non-cuda"))?;
        let s_buf = scales.as_cuda_mut().ok_or(SynaptixError::Unsupported("scales non-cuda"))?;
        let rs_buf = row_scale.as_cuda_mut().ok_or(SynaptixError::Unsupported("row_scale non-cuda"))?;
        crate::ops::quant::mxfp8::silu_mul_quantize_nvfp4_rowscale_u8(
            &qk,
            &stream,
            gu_buf.slice(),
            0,
            p_buf.slice_mut(),
            s_buf.slice_mut(),
            rs_buf.slice_mut(),
            rows as u32,
            inter as u32,
            target,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn logit_scale_softcap_impl(
        &self,
        dtype: DType,
        x: &Storage,
        y: &mut Storage,
        n: usize,
        scale: f32,
        cap: f32,
        _stream: &Stream,
    ) -> Result<()> {
        let bf16 = match dtype {
            DType::BF16 => true,
            DType::F16 => false,
            _ => return Err(SynaptixError::Unsupported("logit_scale_softcap: F16|BF16")),
        };
        let (ctx, stream) = ctx_stream_of(x, "logit_scale_softcap")?;
        let k = crate::ops::decode::LlmDecodeKernels::for_context(&ctx)?;
        crate::ops::decode::logit_scale_softcap(
            &k,
            &stream,
            bf16,
            dptr(x, 0, "logit_scale_softcap: x")?,
            dptr(y, 0, "logit_scale_softcap: y")?,
            n,
            scale,
            cap,
        )
    }

    pub(super) fn dec_geglu_impl(
        &self,
        gate: (&Storage, usize),
        up: (&Storage, usize),
        stride: usize,
        dtype: DType,
        silu: bool,
        out: &mut Storage,
        rows: usize,
        inter: usize,
        topk: Option<synaptix_core::backend::DecTopk<'_>>,
        _stream: &Stream,
    ) -> Result<()> {
        use crate::ops::decode::{self as ld, TopkArgs};
        let (ctx, stream) = ctx_stream_of(gate.0, "dec_geglu")?;
        let k = ld::LlmDecodeKernels::for_context(&ctx)?;
        let bf16 = match dtype {
            DType::BF16 => true,
            DType::F16 => false,
            _ => return Err(SynaptixError::Unsupported("dec_geglu: dtype F16|BF16")),
        };
        let ta = match topk {
            Some(t) => TopkArgs {
                logits: dptr(t.logits, 0, "dec_geglu: logits")?,
                pes: dptr_opt(t.pes, "dec_geglu: pes")?,
                idx: dptr(t.idx, 0, "dec_geglu: idx")?,
                w: dptr(t.w, 0, "dec_geglu: w")?,
                acc_zero: dptr(t.acc, 0, "dec_geglu: acc")?,
                e: t.e as u32,
                k: t.k as u32,
                h: t.h as u32,
            },
            None => TopkArgs::default(),
        };
        ld::geglu_plain(
            &k,
            &stream,
            bf16,
            silu,
            dptr(gate.0, gate.1, "dec_geglu: gate")?,
            dptr(up.0, up.1, "dec_geglu: up")?,
            stride as u64,
            dptr(out, 0, "dec_geglu: out")?,
            rows as u32,
            inter as u32,
            ta,
        )
    }

    pub(super) fn dec_router_logits_impl(
        &self,
        dtype: DType,
        w: &Storage,
        x: (&Storage, usize),
        out: &mut Storage,
        e: usize,
        h: usize,
        _stream: &Stream,
    ) -> Result<()> {
        use crate::ops::decode as ld;
        let (ctx, stream) = ctx_stream_of(w, "dec_router_logits")?;
        let k = ld::LlmDecodeKernels::for_context(&ctx)?;
        let bf16 = match dtype {
            DType::BF16 => true,
            DType::F16 => false,
            _ => return Err(SynaptixError::Unsupported("dec_router_logits: dtype F16|BF16")),
        };
        ld::router_logits(
            &k,
            &stream,
            bf16,
            dptr(w, 0, "dec_router_logits: w")?,
            dptr(x.0, x.1, "dec_router_logits: x")?,
            dptr(out, 0, "dec_router_logits: out")?,
            e as u32,
            h as u32,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dec_attn_prep_impl(
        &self,
        dtype: DType,
        q: (&Storage, usize),
        k: (&Storage, usize),
        v: Option<(&Storage, usize)>,
        q_norm: Option<&Storage>,
        k_norm: Option<&Storage>,
        v_norm: bool,
        cos: &Storage,
        sin: &Storage,
        pos: &Storage,
        rotary_dim: usize,
        kv_pos: &Storage,
        q_out: &mut Storage,
        k_cache: &mut Storage,
        v_cache: &mut Storage,
        kv_scales: Option<(&mut Storage, &mut Storage)>,
        kv_fmt: u8,
        max_seq: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        q_stride: usize,
        eps: f32,
        _stream: &Stream,
    ) -> Result<()> {
        use crate::ops::decode as ld;
        let f16 = match dtype {
            DType::F16 => true,
            DType::BF16 => false,
            _ => return Err(SynaptixError::Unsupported("dec_attn_prep: тип bf16/f16")),
        };
        let (ctx, stream) = ctx_stream_of(q.0, "dec_attn_prep")?;
        let kk = ld::LlmDecodeKernels::for_context(&ctx)?;
        let (ksc, vsc) = match kv_scales {
            Some((ks, vs)) => (dptr(ks, 0, "dec_attn_prep: k_scale")?, dptr(vs, 0, "dec_attn_prep: v_scale")?),
            None => (0, 0),
        };
        ld::attn_prep(
            &kk,
            &stream,
            f16,
            dptr(q.0, q.1, "dec_attn_prep: q")?,
            dptr(k.0, k.1, "dec_attn_prep: k")?,
            match v {
                Some((st, off)) => dptr(st, off, "dec_attn_prep: v")?,
                None => 0,
            },
            dptr_opt(q_norm, "dec_attn_prep: q_norm")?,
            dptr_opt(k_norm, "dec_attn_prep: k_norm")?,
            v_norm,
            dptr(cos, 0, "dec_attn_prep: cos")?,
            dptr(sin, 0, "dec_attn_prep: sin")?,
            dptr(pos, 0, "dec_attn_prep: pos")?,
            rotary_dim as u32,
            dptr(kv_pos, 0, "dec_attn_prep: kv_pos")?,
            dptr(q_out, 0, "dec_attn_prep: q_out")?,
            dptr(k_cache, 0, "dec_attn_prep: k_cache")?,
            dptr(v_cache, 0, "dec_attn_prep: v_cache")?,
            ksc,
            vsc,
            max_seq as u32,
            nh as u32,
            nkv as u32,
            hd as u32,
            q_stride as u32,
            eps,
            kv_fmt,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dec_gemv_grouped_impl(
        &self,
        groups: &[(&QuantWeight, usize)],
        x_packed: &Storage,
        x_scales: &Storage,
        row_scale: Option<&Storage>,
        out: &mut Storage,
        out_dtype: DType,
        router: Option<(&Storage, &Storage, &mut Storage, usize)>,
        _stream: &Stream,
    ) -> Result<()> {
        let first = groups
            .first()
            .ok_or(SynaptixError::Unsupported("dec_gemv_grouped: пустая группа"))?
            .0;
        let router_rows = match router {
            Some((w, x, logits, e)) => crate::ops::gemm::nvfp4::gemv::RouterRows {
                w: dptr(w, 0, "dec_gemv_grouped: роутер w")?,
                x: dptr(x, 0, "dec_gemv_grouped: роутер x")?,
                logits: dptr(logits, 0, "dec_gemv_grouped: логиты")?,
                rows: e as u32,
            },
            None => crate::ops::gemm::nvfp4::gemv::RouterRows::default(),
        };
        let rs_ptr = dptr_opt(row_scale, "dec_gemv_grouped: row_scale")?;
        let (ctx, stream) = ctx_stream_of(x_packed, "dec_gemv_grouped")?;
        let bf16 = match out_dtype {
            DType::BF16 => true,
            DType::F16 => false,
            _ => return Err(SynaptixError::Unsupported("dec_gemv_grouped: выход F16|BF16")),
        };
        let k = first.k();
        let out_base = dptr(out, 0, "dec_gemv_grouped: out")?;
        for (w, _) in groups {
            if w.k() != k || w.dtype() != first.dtype() {
                return Err(SynaptixError::Unsupported("dec_gemv_grouped: веса разной K или формата"));
            }
        }
        let xp = x_packed
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("dec_gemv_grouped: x non-cuda"))?;
        let xs = x_scales
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("dec_gemv_grouped: scales non-cuda"))?;
        match first.dtype() {
            DType::NVFP4 if first.is_a16() && router_rows.rows == 0 => {
                use crate::ops::gemm::nvfp4::gemv::GemvGroup;
                use crate::ops::gemm::nvfp4::w4a16::{nvfp4_w4a16_gemv_grouped, Nvfp4W4a16Kernels};
                let kernels = if bf16 {
                    Nvfp4W4a16Kernels::for_context_bf16(&ctx)?
                } else {
                    Nvfp4W4a16Kernels::for_context(&ctx)?
                };
                let mut gs = Vec::with_capacity(groups.len());
                for (w, off) in groups {
                    w.ensure_shuffled()?;
                    let (wa, sa) = w
                        .shuffled_addr()
                        .ok_or(SynaptixError::Unsupported("dec_gemv_grouped: нет перемешанной копии"))?;
                    gs.push(GemvGroup { w_shuf: wa, scales: sa, out: out_base + *off as u64, n: w.n() as u32, global: w.global() });
                }
                nvfp4_w4a16_gemv_grouped(&kernels, &stream, &gs, xp.slice(), k as u32)
            }
            DType::NVFP4 => {
                use crate::ops::gemm::nvfp4::gemv::{self as gv, GemvGroup};
                let kernels = if bf16 {
                    gv::Nvfp4MmaGemvShufKernels::for_context_bf16(&ctx)?
                } else {
                    gv::Nvfp4MmaGemvShufKernels::for_context(&ctx)?
                };
                let mut gs = Vec::with_capacity(groups.len());
                for (w, off) in groups {
                    w.ensure_shuffled()?;
                    let (wa, sa) = w
                        .shuffled_addr()
                        .ok_or(SynaptixError::Unsupported("dec_gemv_grouped: нет перемешанной копии"))?;
                    gs.push(GemvGroup { w_shuf: wa, scales: sa, out: out_base + *off as u64, n: w.n() as u32, global: w.global() });
                }
                gv::nvfp4_gemv_grouped_splitk_scaled(&kernels, &stream, &gs, &xp.slice().slice(..), &xs.slice().slice(..), k as u32, router_rows, rs_ptr)
            }
            DType::MXFP8 if router_rows.rows > 0 => {
                Err(SynaptixError::Unsupported("dec_gemv_grouped: роутер только в NVFP4-запуске"))
            }
            DType::MXFP8 => {
                use crate::ops::gemm::mxfp8::gemv::{self as gm, MxGemvGroup};
                let kernels = if bf16 {
                    gm::GemvMxfp8Kernels::for_context_bf16(&ctx)?
                } else {
                    gm::GemvMxfp8Kernels::for_context(&ctx)?
                };
                let mut gs = Vec::with_capacity(groups.len());
                for (w, off) in groups {
                    let packed = w
                        .packed_arc()
                        .ok_or(SynaptixError::Unsupported("dec_gemv_grouped: packed освобождён"))?;
                    let wa = packed
                        .device_address()
                        .ok_or(SynaptixError::Unsupported("dec_gemv_grouped: вес не на карте"))?;
                    let sa = w
                        .scales()
                        .device_address()
                        .ok_or(SynaptixError::Unsupported("dec_gemv_grouped: масштабы не на карте"))?;
                    gs.push(MxGemvGroup { w: wa, scales: sa, out: out_base + *off as u64, n: w.n() as u32 });
                }
                gm::gemv_mxfp8_grouped(&kernels, &stream, &gs, &xp.slice().slice(..), &xs.slice().slice(..), k as u32)
            }
            _ => Err(SynaptixError::Unsupported("dec_gemv_grouped: формат веса")),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dec_gemv_indexed_impl(
        &self,
        w_table: &Storage,
        s_table: &Storage,
        idx: &Storage,
        x_packed: &Storage,
        x_scales: &Storage,
        rows_per_pair: bool,
        out: synaptix_core::backend::DecIndexedOut<'_>,
        n: usize,
        k: usize,
        experts: usize,
        pairs: usize,
        _stream: &Stream,
    ) -> Result<()> {
        use synaptix_core::backend::DecIndexedOut;
        use crate::ops::gemm::nvfp4::gemv::{self as gv, IndexedEpilogue};
        let (ctx, stream) = ctx_stream_of(w_table, "dec_gemv_indexed")?;
        let (epilogue, bf16) = match out {
            DecIndexedOut::Rows { out, dtype } => (
                IndexedEpilogue::Rows { out: dptr(out, 0, "dec_gemv_indexed: out")? },
                match dtype {
                    DType::BF16 => true,
                    DType::F16 => false,
                    _ => return Err(SynaptixError::Unsupported("dec_gemv_indexed: строки F16|BF16")),
                },
            ),
            DecIndexedOut::Accumulate { acc, wts } => (
                IndexedEpilogue::Accumulate {
                    acc: dptr(acc, 0, "dec_gemv_indexed: acc")?,
                    wts: dptr(wts, 0, "dec_gemv_indexed: wts")?,
                },
                false,
            ),
        };
        let kernels = if bf16 {
            gv::Nvfp4MmaGemvShufKernels::for_context_bf16(&ctx)?
        } else {
            gv::Nvfp4MmaGemvShufKernels::for_context(&ctx)?
        };
        fn cuda<'a>(st: &'a Storage, what: &str) -> Result<&'a CudaBuf> {
            st.as_cuda().ok_or_else(|| SynaptixError::Cuda(format!("dec_gemv_indexed: {what} не на карте")))
        }
        let wt = cuda(w_table, "таблица весов")?;
        let st = cuda(s_table, "таблица масштабов")?;
        let ib = cuda(idx, "idx")?;
        let xp = cuda(x_packed, "активация")?;
        let xs = cuda(x_scales, "масштабы активации")?;
        let wt_v = unsafe { wt.slice().transmute::<u64>(experts) }
            .ok_or_else(|| SynaptixError::Cuda("dec_gemv_indexed: transmute таблицы".into()))?;
        let st_v = unsafe { st.slice().transmute::<u64>(experts) }
            .ok_or_else(|| SynaptixError::Cuda("dec_gemv_indexed: transmute масштабов".into()))?;
        let idx_v = unsafe { ib.slice().transmute::<u32>(pairs) }
            .ok_or_else(|| SynaptixError::Cuda("dec_gemv_indexed: transmute idx".into()))?;
        gv::nvfp4_gemv_indexed_splitk(
            &kernels,
            &stream,
            &wt_v,
            &st_v,
            &idx_v,
            &xp.slice().slice(..),
            &xs.slice().slice(..),
            rows_per_pair,
            epilogue,
            n as u32,
            k as u32,
            experts as u32,
            pairs as u32,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dec_flash_gqa_impl(
        &self,
        dtype: DType,
        q: &Storage,
        k: &Storage,
        v: &Storage,
        kv_scales: Option<(&Storage, &Storage)>,
        kv_fmt: u8,
        tkv: &Storage,
        scale: f32,
        window: usize,
        cap: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        splits: usize,
        parts: (&mut Storage, &mut Storage, &mut Storage),
        gate: Option<(&Storage, usize, usize)>,
        out: Option<&mut Storage>,
        out_mx: Option<(&mut Storage, &mut Storage)>,
        _stream: &Stream,
    ) -> Result<()> {
        use crate::ops::attention::decode::gqa as fg;
        let f16 = match dtype {
            DType::F16 => true,
            DType::BF16 => false,
            _ => return Err(SynaptixError::Unsupported("dec_flash_gqa: тип bf16/f16")),
        };
        let out_p = match out {
            Some(o) => dptr(o, 0, "dec_flash_gqa: out")?,
            None => 0,
        };
        let (mxp, mxs) = match out_mx {
            Some((p, sc)) => (dptr(p, 0, "dec_flash_gqa: mx packed")?, dptr(sc, 0, "dec_flash_gqa: mx scales")?),
            None => (0, 0),
        };
        if out_p == 0 && mxp == 0 {
            return Err(SynaptixError::Unsupported("dec_flash_gqa: нужен хотя бы один выход"));
        }
        let (ksc, vsc) = match kv_scales {
            Some((ks, vs)) => (dptr(ks, 0, "dec_flash_gqa: k_scale")?, dptr(vs, 0, "dec_flash_gqa: v_scale")?),
            None => (0, 0),
        };
        let (gate_p, gate_stride) = match gate {
            Some((g, off, stride)) => (dptr(g, off, "dec_flash_gqa: gate")?, stride as u32),
            None => (0, 0),
        };
        let (ctx, stream) = ctx_stream_of(q, "dec_flash_gqa")?;
        let kk = fg::FlashDecodeGqaKernels::for_context(&ctx)?;
        fg::flash_decode_gqa(
            &kk,
            &stream,
            f16,
            dptr(q, 0, "dec_flash_gqa: q")?,
            dptr(k, 0, "dec_flash_gqa: k")?,
            dptr(v, 0, "dec_flash_gqa: v")?,
            ksc,
            vsc,
            kv_fmt,
            dptr(tkv, 0, "dec_flash_gqa: tkv")?,
            scale,
            window as u32,
            cap as u32,
            nh as u32,
            nkv as u32,
            hd as u32,
            splits as u32,
            dptr(parts.0, 0, "dec_flash_gqa: m")?,
            dptr(parts.1, 0, "dec_flash_gqa: l")?,
            dptr(parts.2, 0, "dec_flash_gqa: acc")?,
            gate_p,
            gate_stride,
            out_p,
            mxp,
            mxs,
        )
    }

    pub(super) fn dec_flash_gqa_supported_impl(&self, hd: usize, nrep: usize, kv_fmt: u8) -> bool {
        let Ok(ctx) = synaptix_core::device::cuda::get(0) else { return false };
        crate::ops::attention::decode::gqa::FlashDecodeGqaKernels::for_context(&ctx)
            .map(|k| k.supports(hd as u32, nrep as u32, kv_fmt))
            .unwrap_or(false)
    }

}
