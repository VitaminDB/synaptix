use synaptix_core::backend::{Backend, BinaryOp, ReduceOp, UnaryOp};
use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};
use synaptix_core::stream::Stream;
use synaptix_core::tensor::layout::Layout;
use synaptix_core::tensor::storage::{CudaBuf, Storage};
use super::*;

impl CudaBackend {
    pub(super) fn device_kind_impl(&self) -> Device {
        Device::Cuda(0)
    }

    pub(super) fn quant_native_impl(&self, dtype: DType, device: Device) -> bool {
        match device {
            Device::Cuda(ord) => crate::runtime::caps::DeviceCaps::for_ordinal(ord)
                .map(|c| c.quant_native(dtype))
                .unwrap_or(false),
            _ => false,
        }
    }

    pub(super) fn alloc_zeros_impl(&self, n_bytes: usize, device: Device) -> Result<Storage> {
        let ord = match device {
            Device::Cuda(i) => i,
            _ => {
                return Err(SynaptixError::Unsupported(
                    "CudaBackend::alloc_zeros on non-Cuda",
                ))
            }
        };
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let buf = match synaptix_core::device::cuda::alloc_act_zeros::<u8>(&stream, n_bytes) {
            Ok(b) => b,
            Err(e) if synaptix_core::device::cuda::graph_capturing() => {
                return Err(SynaptixError::Cuda(format!(
                    "alloc_zeros({n_bytes}) под graph capture: {e:?}"
                )));
            }
            Err(_) => {

                let _ = synaptix_core::device::cuda::synchronize_all(ord);
                let _ = synaptix_core::memory::cuda_pool::trim_pools_on_oom(ord);
                {

                    let mut got = None;
                    for attempt in 0..5u32 {
                        std::thread::sleep(std::time::Duration::from_millis(50 * attempt as u64));
                        ask_caches(device, attempt, n_bytes);
                        let _ = synaptix_core::device::cuda::synchronize_all(ord);
                        let _ = synaptix_core::memory::cuda_pool::trim_pools_on_oom(ord);
                        if let Ok(b) = synaptix_core::device::cuda::alloc_act_zeros::<u8>(&stream, n_bytes) {
                            got = Some(b);
                            break;
                        }
                    }
                    got.ok_or_else(|| {
                        for (bytes, count) in
                            synaptix_core::memory::cuda_pool::live_alloc_top(12)
                        {
                            eprintln!("[OOM_TOP] {bytes:>12} B × {count} = {:.2}GB",
                                bytes as f64 * count as f64 / 1e9);
                        }
                        eprintln!("[OOM_BT] alloc_zeros({n_bytes}):\n{}",
                            std::backtrace::Backtrace::force_capture());
                        SynaptixError::Cuda(format!("alloc_zeros({n_bytes}) after trim+retries: OOM"))
                    })?
                }
            }
        };
        let ctx = synaptix_core::device::cuda::get(ord)?;
        Ok(Storage::Cuda(CudaBuf::new(ctx, stream, buf, ord)))
    }

    pub(super) fn alloc_uninit_impl(&self, n_bytes: usize, device: Device) -> Result<Storage> {
        let ord = match device {
            Device::Cuda(i) => i,
            _ => {
                return Err(SynaptixError::Unsupported(
                    "CudaBackend::alloc_uninit on non-Cuda",
                ))
            }
        };
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let buf = match unsafe { synaptix_core::device::cuda::alloc_act_uninit::<u8>(&stream, n_bytes) } {
            Ok(b) => b,
            Err(e) if synaptix_core::device::cuda::graph_capturing() => {
                return Err(SynaptixError::Cuda(format!(
                    "alloc_uninit({n_bytes}) под graph capture: {e:?}"
                )));
            }
            Err(_) => {

                let _ = synaptix_core::device::cuda::synchronize_all(ord);
                let _ = synaptix_core::memory::cuda_pool::trim_pools_on_oom(ord);
                {

                    let mut got = None;
                    for attempt in 0..5u32 {
                        std::thread::sleep(std::time::Duration::from_millis(50 * attempt as u64));
                        ask_caches(device, attempt, n_bytes);
                        let _ = synaptix_core::device::cuda::synchronize_all(ord);
                        let _ = synaptix_core::memory::cuda_pool::trim_pools_on_oom(ord);
                        if let Ok(b) = unsafe { synaptix_core::device::cuda::alloc_act_uninit::<u8>(&stream, n_bytes) } {
                            got = Some(b);
                            break;
                        }
                    }
                    got.ok_or_else(|| {
                        for (bytes, count) in
                            synaptix_core::memory::cuda_pool::live_alloc_top(12)
                        {
                            eprintln!("[OOM_TOP] {bytes:>12} B × {count} = {:.2}GB",
                                bytes as f64 * count as f64 / 1e9);
                        }
                        let (free, total) =
                            synaptix_core::device::cuda::mem_info(ord).unwrap_or((0, 0));
                        let (rsv, used) =
                            synaptix_core::memory::cuda_pool::cuda_mempool_stats(ord)
                                .unwrap_or((0, 0));
                        eprintln!(
                            "[OOM_SUM] live={:.2}GB free={:.2}GB total={:.2}GB pool_rsv={:.2}GB pool_used={:.2}GB",
                            synaptix_core::memory::cuda_pool::cuda_allocated_bytes() as f64 / 1e9,
                            free as f64 / 1e9, total as f64 / 1e9,
                            rsv as f64 / 1e9, used as f64 / 1e9
                        );
                        eprintln!("[OOM_BT] alloc_uninit({n_bytes}):\n{}",
                            std::backtrace::Backtrace::force_capture());
                        SynaptixError::Cuda(format!("alloc_uninit({n_bytes}) after trim+retries: OOM"))
                    })?
                }
            }
        };
        let ctx = synaptix_core::device::cuda::get(ord)?;
        Ok(Storage::Cuda(CudaBuf::new(ctx, stream, buf, ord)))
    }

    pub(super) fn copy_impl(
        &self,
        src: (&Storage, &Layout),
        dst: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        let src_lo = src.1;
        let dst_lo = dst.1;

        if src_lo.strides().is_contiguous(src_lo.shape())
            && dst_lo.is_contiguous()
            && src_lo.dtype() == dst_lo.dtype()
        {
            let nbytes = src_lo.dtype().bytes_for_numel(src_lo.numel());
            let src_off = src_lo.byte_offset();
            let dst_off = dst_lo.byte_offset();
            let src_buf = src
                .0
                .as_cuda()
                .ok_or(SynaptixError::Unsupported("cuda copy: src non-cuda"))?;
            let dst_len = dst
                .0
                .as_cuda()
                .map(|b| b.slice().len())
                .unwrap_or(0);
            if nbytes == 0 {
                return Ok(());
            }
            if src_off + nbytes <= src_buf.slice().len() && dst_off + nbytes <= dst_len {
                let ord = src_buf.ordinal();
                let src_stream = src_buf.stream().clone();
                let dst_buf = dst
                    .0
                    .as_cuda_mut()
                    .ok_or(SynaptixError::Unsupported("cuda copy: dst non-cuda"))?;
                let stream = synaptix_core::device::cuda::compute_stream_for(&src_stream, ord)?;
                let src_view = src_buf.slice().slice(src_off..src_off + nbytes);
                let mut dst_view = dst_buf.slice_mut().slice_mut(dst_off..dst_off + nbytes);
                stream
                    .memcpy_dtod(&src_view, &mut dst_view)
                    .map_err(|e| SynaptixError::Cuda(format!("memcpy_dtod: {e:?}")))?;
                return Ok(());
            }
        }

        if !dst_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let ctx = src
            .0
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda copy: src non-cuda"))?
            .device()
            .clone();
        let kernels = crate::ops::elementwise::ops::ElementwiseKernels::for_context(&ctx)?;
        crate::ops::elementwise::ops::run_unary(&kernels, UnaryOp::Identity, src, dst)
    }

    pub(super) fn cast_impl(
        &self,
        src: (&Storage, &Layout),
        dst: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        let ctx = src
            .0
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda cast: src non-cuda"))?
            .device()
            .clone();
        let kernels = crate::ops::elementwise::ops::ElementwiseKernels::for_context(&ctx)?;
        crate::ops::elementwise::ops::run_cast(&kernels, src, dst)
    }

    pub(super) fn unary_impl(
        &self,
        op: UnaryOp,
        src: (&Storage, &Layout),
        dst: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        let ctx = src
            .0
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda unary: src non-cuda"))?
            .device()
            .clone();
        let kernels = crate::ops::elementwise::ops::ElementwiseKernels::for_context(&ctx)?;
        crate::ops::elementwise::ops::run_unary(&kernels, op, src, dst)
    }

    pub(super) fn binary_impl(
        &self,
        op: BinaryOp,
        a: (&Storage, &Layout),
        b: (&Storage, &Layout),
        dst: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        let ctx =
            a.0.as_cuda()
                .ok_or(SynaptixError::Unsupported("cuda binary: a non-cuda"))?
                .device()
                .clone();
        let kernels = crate::ops::elementwise::ops::ElementwiseKernels::for_context(&ctx)?;
        crate::ops::elementwise::ops::run_binary(&kernels, op, a, b, dst)
    }

    pub(super) fn ternary_fused_impl(
        &self,
        kind: u8,
        x: (&Storage, &Layout),
        b: (&Storage, &Layout),
        c: (&Storage, &Layout),
        dst: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        use crate::ops::elementwise::ops::TernaryFusedKind;
        let ctx =
            x.0.as_cuda()
                .ok_or(SynaptixError::Unsupported("ternary fused: x non-cuda"))?
                .device()
                .clone();
        let kernels = crate::ops::elementwise::ops::ElementwiseKernels::for_context(&ctx)?;
        let k = match kind {
            0 => TernaryFusedKind::FmaFlat,
            1 => TernaryFusedKind::FmaRowb,
            2 => TernaryFusedKind::ModRowb,
            3 => TernaryFusedKind::ModFlat,
            _ => return Err(SynaptixError::Unsupported("ternary fused: kind")),
        };
        crate::ops::elementwise::ops::run_ternary_fused(&kernels, k, x, b, c, dst)
    }

    pub(super) fn hadamard_block_impl(
        &self,
        x: (&Storage, &Layout),
        signs: Option<(&Storage, &Layout)>,
        dst: (&mut Storage, &Layout),
        block_size: usize,
        inverse: bool,
        _stream: &Stream,
    ) -> Result<()> {
        let cb = x
            .0
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("hadamard_block: x non-cuda"))?;
        let ctx = cb.device().clone();
        let cu_stream = synaptix_core::device::cuda::default_stream(cb.ordinal())?;
        let kernels = crate::ops::quant::hadamard::HadamardKernels::for_context(&ctx)?;
        crate::ops::quant::hadamard::run_hadamard_block(
            &kernels,
            &cu_stream,
            x,
            signs,
            dst,
            block_size,
            inverse,
        )
    }

    pub(super) fn silu_and_mul_impl(
        &self,
        gate: (&Storage, &Layout),
        up: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        use crate::ops::elementwise::activations::silu_mul::{
            silu_and_mul_bf16, silu_and_mul_f16, silu_and_mul_f32, SiluAndMulKernels,
        };
        let (g_st, g_lo) = gate;
        let (u_st, u_lo) = up;
        let (o_st, o_lo) = out;
        let dtype = g_lo.dtype();
        if u_lo.dtype() != dtype || o_lo.dtype() != dtype {
            return Err(SynaptixError::Unsupported(
                "cuda silu_and_mul: dtype mismatch",
            ));
        }
        if !g_lo.is_contiguous() || !u_lo.is_contiguous() || !o_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        if g_lo.numel() != u_lo.numel() || g_lo.numel() != o_lo.numel() {
            return Err(SynaptixError::Unsupported(
                "cuda silu_and_mul: shape mismatch",
            ));
        }
        let total = g_lo.numel();
        if total == 0 {
            return Ok(());
        }
        let g_buf = g_st.as_cuda().ok_or(SynaptixError::Unsupported(
            "cuda silu_and_mul: gate non-cuda",
        ))?;
        let u_buf = u_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda silu_and_mul: up non-cuda"))?;
        let o_buf = o_st.as_cuda_mut().ok_or(SynaptixError::Unsupported(
            "cuda silu_and_mul: out non-cuda",
        ))?;
        let ctx = g_buf.device().clone();
        let ord = g_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = SiluAndMulKernels::for_context(&ctx)?;
        let total_u32 = u32::try_from(total)
            .map_err(|_| SynaptixError::Cuda(format!("silu_and_mul: total {total} > u32::MAX")))?;
        let esz = (dtype.size_in_bits() / 8) as usize;
        let g_byte_off = g_lo.byte_offset();
        let u_byte_off = u_lo.byte_offset();
        let total_bytes = total * esz;
        match dtype {
            DType::F32 => {
                let g_view = unsafe {
                    g_buf
                        .slice()
                        .slice(g_byte_off..g_byte_off + total_bytes)
                        .transmute::<f32>(total)
                }
                .ok_or_else(|| SynaptixError::Cuda("silu_and_mul: transmute gate".into()))?;
                let u_view = unsafe {
                    u_buf
                        .slice()
                        .slice(u_byte_off..u_byte_off + total_bytes)
                        .transmute::<f32>(total)
                }
                .ok_or_else(|| SynaptixError::Cuda("silu_and_mul: transmute up".into()))?;
                let mut o_re = o_buf.slice_mut().slice_mut(..total_bytes);
                let mut o_view = unsafe { o_re.transmute_mut::<f32>(total) }
                    .ok_or_else(|| SynaptixError::Cuda("silu_and_mul: transmute out".into()))?;
                silu_and_mul_f32(&kernels, &stream, &g_view, &u_view, &mut o_view, total_u32)
            }
            DType::F16 => {
                let g_view = unsafe {
                    g_buf
                        .slice()
                        .slice(g_byte_off..g_byte_off + total_bytes)
                        .transmute::<half::f16>(total)
                }
                .ok_or_else(|| SynaptixError::Cuda("silu_and_mul: transmute gate".into()))?;
                let u_view = unsafe {
                    u_buf
                        .slice()
                        .slice(u_byte_off..u_byte_off + total_bytes)
                        .transmute::<half::f16>(total)
                }
                .ok_or_else(|| SynaptixError::Cuda("silu_and_mul: transmute up".into()))?;
                let mut o_re = o_buf.slice_mut().slice_mut(..total_bytes);
                let mut o_view = unsafe { o_re.transmute_mut::<half::f16>(total) }
                    .ok_or_else(|| SynaptixError::Cuda("silu_and_mul: transmute out".into()))?;
                silu_and_mul_f16(&kernels, &stream, &g_view, &u_view, &mut o_view, total_u32)
            }
            DType::BF16 => {
                let g_view = unsafe {
                    g_buf
                        .slice()
                        .slice(g_byte_off..g_byte_off + total_bytes)
                        .transmute::<half::bf16>(total)
                }
                .ok_or_else(|| SynaptixError::Cuda("silu_and_mul: transmute gate".into()))?;
                let u_view = unsafe {
                    u_buf
                        .slice()
                        .slice(u_byte_off..u_byte_off + total_bytes)
                        .transmute::<half::bf16>(total)
                }
                .ok_or_else(|| SynaptixError::Cuda("silu_and_mul: transmute up".into()))?;
                let mut o_re = o_buf.slice_mut().slice_mut(..total_bytes);
                let mut o_view = unsafe { o_re.transmute_mut::<half::bf16>(total) }
                    .ok_or_else(|| SynaptixError::Cuda("silu_and_mul: transmute out".into()))?;
                silu_and_mul_bf16(&kernels, &stream, &g_view, &u_view, &mut o_view, total_u32)
            }
            other => Err(SynaptixError::Unsupported(Box::leak(
                format!("cuda silu_and_mul: dtype {other:?}").into_boxed_str(),
            ))),
        }
    }

    pub(super) fn scale_act_impl(
        &self,
        x: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        n: usize,
        scale: f32,
        act: u32,
        _stream: &Stream,
    ) -> Result<()> {
        for lo in [x.1, out.1] {
            if lo.dtype() != DType::F16 || !lo.strides().is_contiguous(lo.shape()) {
                return Err(SynaptixError::Unsupported("scale_act: только contiguous F16"));
            }
        }
        let xb = x.0.as_cuda().ok_or(SynaptixError::Unsupported("scale_act: non-cuda"))?;
        let ctx = xb.device().clone();
        let stream = synaptix_core::device::cuda::default_stream(xb.ordinal())?;
        let k = crate::models::qwen4::Qwen4DecodeKernels::for_context(&ctx)?;
        let (xo, oo) = (x.1.byte_offset(), out.1.byte_offset());
        let ob = out.0.as_cuda_mut().ok_or(SynaptixError::Unsupported("scale_act: out non-cuda"))?;
        crate::models::qwen4::scale_act_f16(
            &k,
            &stream,
            (xb.slice(), xo),
            (ob.slice_mut(), oo),
            n as u32,
            scale,
            act,
        )
    }

    pub(super) fn weighted_rows_sum_impl(
        &self,
        parts: (&Storage, &Layout),
        w: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        t: usize,
        kk: usize,
        h: usize,
        _stream: &Stream,
    ) -> Result<()> {
        let dt = parts.1.dtype();
        if !matches!(dt, DType::F16 | DType::BF16) || out.1.dtype() != dt {
            return Err(SynaptixError::Unsupported("weighted_rows_sum: только contiguous F16/BF16"));
        }
        for lo in [parts.1, out.1] {
            if !lo.strides().is_contiguous(lo.shape()) {
                return Err(SynaptixError::Unsupported("weighted_rows_sum: только contiguous F16/BF16"));
            }
        }
        if w.1.dtype() != DType::F32 || !w.1.strides().is_contiguous(w.1.shape()) {
            return Err(SynaptixError::Unsupported("weighted_rows_sum: веса только F32"));
        }
        let pb = parts.0.as_cuda().ok_or(SynaptixError::Unsupported("weighted_rows_sum: non-cuda"))?;
        let wb = w.0.as_cuda().ok_or(SynaptixError::Unsupported("weighted_rows_sum: w non-cuda"))?;
        let ctx = pb.device().clone();
        let stream = synaptix_core::device::cuda::default_stream(pb.ordinal())?;
        let k = crate::models::qwen4::Qwen4DecodeKernels::for_context(&ctx)?;
        let (po, wo, oo) = (parts.1.byte_offset(), w.1.byte_offset(), out.1.byte_offset());
        let ob = out
            .0
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("weighted_rows_sum: out non-cuda"))?;
        crate::models::qwen4::weighted_rows_sum_f16(
            &k,
            &stream,
            (pb.slice(), po),
            (wb.slice(), wo),
            (ob.slice_mut(), oo),
            t as u32,
            kk as u32,
            h as u32,
            dt == DType::BF16,
        )
    }

    pub(super) fn topk_rows_impl(
        &self,
        scores: (&Storage, &Layout),
        indices: (&mut Storage, &Layout),
        values: (&mut Storage, &Layout),
        k: usize,
        _stream: &Stream,
    ) -> Result<()> {
        let (src_st, src_lo) = scores;
        let (idx_st, _idx_lo) = indices;
        let (val_st, _val_lo) = values;
        if src_lo.dtype() != DType::F32 {
            return Err(SynaptixError::Unsupported("topk_rows: только F32"));
        }
        if src_lo.dims().len() != 2 || !src_lo.is_contiguous() || src_lo.offset() != 0 {
            return Err(SynaptixError::Unsupported("topk_rows: ждём contiguous [rows, cols]"));
        }
        let (rows, cols) = (src_lo.dims()[0], src_lo.dims()[1]);
        if cols > crate::ops::reduction::topk::rows::MAX_COLS {
            return Err(SynaptixError::Unsupported("topk_rows: строка шире потолка"));
        }
        let src_buf = src_st.as_cuda().ok_or(SynaptixError::Unsupported("topk_rows: non-cuda"))?;
        let ctx = src_buf.device().clone();
        let ord = src_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::ops::reduction::topk::rows::TopkRowsKernels::for_context(&ctx)?;

        let idx_buf = idx_st.as_cuda_mut().ok_or(SynaptixError::Unsupported("topk_rows: idx non-cuda"))?;
        let idx_slice = idx_buf.slice_mut();
        let val_buf = val_st.as_cuda_mut().ok_or(SynaptixError::Unsupported("topk_rows: val non-cuda"))?;
        crate::ops::reduction::topk::rows::topk_rows_f32(
            &kernels,
            &stream,
            src_buf.slice(),
            idx_slice,
            val_buf.slice_mut(),
            rows as u32,
            cols as u32,
            k as u32,
        )
    }

    pub(super) fn topk_wide_impl(
        &self,
        scores: (&Storage, &Layout),
        valid: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        k: usize,
        _stream: &Stream,
    ) -> Result<()> {
        let (src_st, src_lo) = scores;
        let (val_st, _val_lo) = valid;
        let (out_st, _out_lo) = out;
        if src_lo.dtype() != DType::F32 {
            return Err(SynaptixError::Unsupported("topk_wide: только F32"));
        }
        if src_lo.dims().len() != 2 || !src_lo.is_contiguous() || src_lo.offset() != 0 {
            return Err(SynaptixError::Unsupported("topk_wide: ждём contiguous [rows, cols]"));
        }
        let (rows, cols) = (src_lo.dims()[0], src_lo.dims()[1]);
        let src_buf = src_st.as_cuda().ok_or(SynaptixError::Unsupported("topk_wide: non-cuda"))?;
        let val_buf = val_st.as_cuda().ok_or(SynaptixError::Unsupported("topk_wide: valid non-cuda"))?;
        let ctx = src_buf.device().clone();
        let ord = src_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::ops::reduction::topk::wide::TopkWideKernels::for_context(&ctx)?;
        let out_buf = out_st.as_cuda_mut().ok_or(SynaptixError::Unsupported("topk_wide: out non-cuda"))?;
        crate::ops::reduction::topk::wide::topk_wide_f32(
            &kernels,
            &stream,
            src_buf.slice(),
            val_buf.slice(),
            out_buf.slice_mut(),
            rows as u32,
            cols as u32,
            k as u32,
        )
    }

    pub(super) fn randn_seeded_impl(
        &self,
        out: (&mut Storage, &Layout),
        seed: u64,
        _stream: &Stream,
    ) -> Result<()> {
        let (out_st, out_lo) = out;
        let dtype = out_lo.dtype();
        let n = out_lo.numel();
        let out_buf = out_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda randn_seeded: non-cuda"))?;
        let ctx = out_buf.device().clone();
        let ord = out_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::ops::elementwise::randn::RandnKernels::for_context(&ctx)?;
        crate::ops::elementwise::randn::randn_normal_u8(
            &kernels,
            &stream,
            out_buf.slice_mut(),
            n,
            seed,
            dtype,
        )
    }

    pub(super) fn embed_gather_impl(
        &self,
        table: (&Storage, &Layout),
        ids: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        let (table_st, table_lo) = table;
        let (ids_st, ids_lo) = ids;
        let (out_st, _out_lo) = out;
        let dtype = table_lo.dtype();
        if ids_lo.dtype() != DType::U32 {
            return Err(SynaptixError::Unsupported(
                "cuda embed_gather: ids must be U32",
            ));
        }
        if table_lo.dims().len() != 2 {
            return Err(SynaptixError::Unsupported(
                "cuda embed_gather: table must be [vocab,dim]",
            ));
        }
        if !table_lo.is_contiguous() || !ids_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let vocab = table_lo.dims()[0];
        let dim = table_lo.dims()[1];
        let n_ids = ids_lo.numel();
        let table_buf = table_st.as_cuda().ok_or(SynaptixError::Unsupported(
            "cuda embed_gather: table non-cuda",
        ))?;
        let ctx = table_buf.device().clone();
        let ord = table_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::ops::elementwise::embed::EmbedKernels::for_context(&ctx)?;
        let ids_buf = ids_st.as_cuda().ok_or(SynaptixError::Unsupported(
            "cuda embed_gather: ids non-cuda",
        ))?;
        let ids_off = ids_lo.byte_offset();
        let ids_view = unsafe {
            ids_buf
                .slice()
                .slice(ids_off..ids_off + n_ids * 4)
                .transmute::<u32>(n_ids)
                .ok_or_else(|| SynaptixError::Cuda("embed_gather: transmute ids".into()))?
        };
        let out_buf = out_st.as_cuda_mut().ok_or(SynaptixError::Unsupported(
            "cuda embed_gather: out non-cuda",
        ))?;
        crate::ops::elementwise::embed::embed_gather_u8(
            &kernels,
            &stream,
            table_buf.slice(),
            table_lo.byte_offset(),
            &ids_view,
            out_buf.slice_mut(),
            0,
            n_ids as u32,
            dim as u32,
            vocab as u32,
            dtype,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn embed_gather_nvfp4_impl(
        &self,
        table: &Storage,
        scales: &Storage,
        ids: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        vocab: usize,
        dim: usize,
        global: f32,
        shuffled: bool,
    ) -> Result<()> {
        let (ids_st, ids_lo) = ids;
        let (out_st, out_lo) = out;
        if ids_lo.dtype() != DType::U32 || out_lo.dtype() != DType::F16 || !ids_lo.is_contiguous() {
            return Err(SynaptixError::Unsupported("cuda embed_gather_nvfp4: ids U32 подряд, out F16"));
        }
        let n_ids = ids_lo.numel();
        let table_buf = table.as_cuda().ok_or(SynaptixError::Unsupported("cuda embed_gather_nvfp4: table non-cuda"))?;
        let scales_buf = scales.as_cuda().ok_or(SynaptixError::Unsupported("cuda embed_gather_nvfp4: scales non-cuda"))?;
        let ctx = table_buf.device().clone();
        let stream = synaptix_core::device::cuda::default_stream(table_buf.ordinal())?;
        let kernels = crate::ops::elementwise::embed::EmbedKernels::for_context(&ctx)?;
        let ids_buf = ids_st.as_cuda().ok_or(SynaptixError::Unsupported("cuda embed_gather_nvfp4: ids non-cuda"))?;
        let ids_off = ids_lo.byte_offset();
        let ids_view = unsafe {
            ids_buf
                .slice()
                .slice(ids_off..ids_off + n_ids * 4)
                .transmute::<u32>(n_ids)
                .ok_or_else(|| SynaptixError::Cuda("embed_gather_nvfp4: transmute ids".into()))?
        };
        let out_buf = out_st.as_cuda_mut().ok_or(SynaptixError::Unsupported("cuda embed_gather_nvfp4: out non-cuda"))?;
        crate::ops::elementwise::embed::embed_gather_nvfp4(
            &kernels,
            &stream,
            table_buf.slice(),
            scales_buf.slice(),
            &ids_view,
            out_buf.slice_mut(),
            n_ids as u32,
            dim as u32,
            vocab as u32,
            global,
            shuffled,
        )
    }

    pub(super) fn embed_gather_mxfp8_impl(
        &self,
        table: &Storage,
        scales: &Storage,
        ids: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        vocab: usize,
        dim: usize,
        _stream: &Stream,
    ) -> Result<()> {
        let (ids_st, ids_lo) = ids;
        let (out_st, out_lo) = out;
        if ids_lo.dtype() != DType::U32 {
            return Err(SynaptixError::Unsupported(
                "cuda embed_gather_mxfp8: ids must be U32",
            ));
        }
        if out_lo.dtype() != DType::F16 {
            return Err(SynaptixError::Unsupported(
                "cuda embed_gather_mxfp8: out must be F16",
            ));
        }
        if !ids_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let n_ids = ids_lo.numel();
        let table_buf = table.as_cuda().ok_or(SynaptixError::Unsupported(
            "cuda embed_gather_mxfp8: table non-cuda",
        ))?;
        let scales_buf = scales.as_cuda().ok_or(SynaptixError::Unsupported(
            "cuda embed_gather_mxfp8: scales non-cuda",
        ))?;
        let ctx = table_buf.device().clone();
        let ord = table_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::ops::elementwise::embed::EmbedKernels::for_context(&ctx)?;
        let ids_buf = ids_st.as_cuda().ok_or(SynaptixError::Unsupported(
            "cuda embed_gather_mxfp8: ids non-cuda",
        ))?;
        let ids_off = ids_lo.byte_offset();
        let ids_view = unsafe {
            ids_buf
                .slice()
                .slice(ids_off..ids_off + n_ids * 4)
                .transmute::<u32>(n_ids)
                .ok_or_else(|| SynaptixError::Cuda("embed_gather_mxfp8: transmute ids".into()))?
        };
        let out_buf = out_st.as_cuda_mut().ok_or(SynaptixError::Unsupported(
            "cuda embed_gather_mxfp8: out non-cuda",
        ))?;
        crate::ops::elementwise::embed::embed_gather_mxfp8(
            &kernels,
            &stream,
            table_buf.slice(),
            0,
            scales_buf.slice(),
            0,
            &ids_view,
            out_buf.slice_mut(),
            0,
            n_ids as u32,
            dim as u32,
            vocab as u32,
        )
    }

    pub(super) fn geglu_split_impl(
        &self,
        inp: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        let (in_st, in_lo) = inp;
        let (out_st, _out_lo) = out;
        let dtype = in_lo.dtype();
        if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Err(SynaptixError::Unsupported("cuda geglu_split: dtype"));
        }
        if !in_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let d = in_lo.dims();
        let last = *d
            .last()
            .ok_or(SynaptixError::Unsupported("cuda geglu_split: scalar"))?;
        if last % 2 != 0 {
            return Err(SynaptixError::Unsupported("cuda geglu_split: last dim odd"));
        }
        let inner = last / 2;
        let t = in_lo.numel() / last.max(1);
        let in_buf = in_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda geglu_split: in non-cuda"))?;
        let ctx = in_buf.device().clone();
        let ord = in_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::ops::elementwise::activations::geglu_split::GegluSplitKernels::for_context(&ctx)?;
        let in_slice = in_buf.slice();
        let in_off = in_lo.byte_offset();
        let out_buf = out_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda geglu_split: out non-cuda"))?;
        crate::ops::elementwise::activations::geglu_split::run_geglu_split_u8(
            &kernels,
            &stream,
            in_slice,
            in_off,
            out_buf.slice_mut(),
            0,
            t as u64,
            inner as u32,
            dtype,
        )
    }

    pub(super) fn snake_impl(
        &self,
        x: (&Storage, &Layout),
        a: (&Storage, &Layout),
        binv: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        c: usize,
        t_len: usize,
        _stream: &Stream,
    ) -> Result<()> {
        let (x_st, x_lo) = x;
        let (a_st, a_lo) = a;
        let (binv_st, binv_lo) = binv;
        let (out_st, _out_lo) = out;
        let dtype = x_lo.dtype();
        if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Err(SynaptixError::Unsupported("cuda snake: dtype"));
        }
        if !x_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        if a_lo.dtype() != DType::F32 || binv_lo.dtype() != DType::F32 {
            return Err(SynaptixError::Unsupported("cuda snake: a/binv must be f32"));
        }
        let n = x_lo.numel();
        let x_buf = x_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda snake: x non-cuda"))?;
        let a_buf = a_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda snake: a non-cuda"))?;
        let binv_buf = binv_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda snake: binv non-cuda"))?;
        let ctx = x_buf.device().clone();
        let ord = x_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::ops::elementwise::activations::basic::ActivationsKernels::for_context(&ctx)?;
        let out_buf = out_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda snake: out non-cuda"))?;
        crate::ops::elementwise::activations::basic::run_snake_u8(
            &kernels,
            &stream,
            x_buf.slice(),
            x_lo.byte_offset(),
            a_buf.slice(),
            a_lo.byte_offset(),
            binv_buf.slice(),
            binv_lo.byte_offset(),
            out_buf.slice_mut(),
            0,
            n,
            c as u32,
            t_len as u32,
            dtype,
        )
    }

    fn upsample_nearest2x_common(
        &self,
        input: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        nhwc: bool,
    ) -> Result<()> {
        let (in_st, in_lo) = input;
        let (out_st, _out_lo) = out;
        let dtype = in_lo.dtype();
        if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Err(SynaptixError::Unsupported("cuda upsample2x: dtype"));
        }
        if in_lo.dims().len() != 4 {
            return Err(SynaptixError::Unsupported("cuda upsample2x: rank != 4"));
        }
        if !in_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let d = in_lo.dims();
        let in_buf = in_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda upsample2x: in non-cuda"))?;
        let ctx = in_buf.device().clone();
        let ord = in_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::ops::conv::layout::upsample::Upsample2xKernels::for_context(&ctx)?;
        let in_slice = in_buf.slice();
        let in_off = in_lo.byte_offset();
        let out_buf = out_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda upsample2x: out non-cuda"))?;
        if nhwc {
            crate::ops::conv::layout::upsample::run_upsample2x_nhwc_u8(
                &kernels,
                &stream,
                in_slice,
                in_off,
                out_buf.slice_mut(),
                0,
                d[0] as u32,
                d[1] as u32,
                d[2] as u32,
                d[3] as u32,
                dtype,
            )
        } else {
            crate::ops::conv::layout::upsample::run_upsample2x_u8(
                &kernels,
                &stream,
                in_slice,
                in_off,
                out_buf.slice_mut(),
                0,
                d[0] as u32,
                d[1] as u32,
                d[2] as u32,
                d[3] as u32,
                dtype,
            )
        }
    }

    pub(super) fn upsample_nearest2x_nhwc_impl(
        &self,
        input: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        self.upsample_nearest2x_common(input, out, true)
    }

    pub(super) fn upsample_nearest2x_impl(
        &self,
        input: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        self.upsample_nearest2x_common(input, out, false)
    }

    pub(super) fn upsample_nearest2d_impl(
        &self,
        input: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        stride: (usize, usize),
        _stream: &Stream,
    ) -> Result<()> {
        let (in_st, in_lo) = input;
        let (out_st, _out_lo) = out;
        let dtype = in_lo.dtype();
        if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Err(SynaptixError::Unsupported("cuda upsample2d: dtype"));
        }
        if in_lo.dims().len() != 4 || !in_lo.is_contiguous() {
            return Err(SynaptixError::Unsupported("cuda upsample2d: layout"));
        }
        let d = in_lo.dims();
        let (b, c, h, w) = (d[0], d[1], d[2], d[3]);
        let in_buf = in_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda upsample2d: in non-cuda"))?;
        let ctx = in_buf.device().clone();
        let ord = in_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::ops::conv::layout::upsample::Upsample2xKernels::for_context(&ctx)?;
        let in_slice = in_buf.slice();
        let in_off = in_lo.byte_offset();
        let out_buf = out_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda upsample2d: out non-cuda"))?;
        crate::ops::conv::layout::upsample::run_upsample2d_u8(
            &kernels,
            &stream,
            in_slice,
            in_off,
            out_buf.slice_mut(),
            0,
            b as u32,
            c as u32,
            h as u32,
            w as u32,
            stride.0 as u32,
            stride.1 as u32,
            dtype,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn pixel_shuffle_crop_bias_impl(
        &self,
        input: (&Storage, &Layout),
        bias: Option<(&Storage, &Layout)>,
        out: (&mut Storage, &Layout),
        stride: (usize, usize),
        pad: (usize, usize),
        _stream: &Stream,
    ) -> Result<()> {
        let (in_st, in_lo) = input;
        let (out_st, out_lo) = out;
        let dtype = in_lo.dtype();
        if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Err(SynaptixError::Unsupported("cuda pixel_shuffle: dtype"));
        }
        if in_lo.dims().len() != 4 || !in_lo.is_contiguous() {
            return Err(SynaptixError::Unsupported("cuda pixel_shuffle: layout"));
        }
        let d = in_lo.dims();
        let od = out_lo.dims();
        let (b, h_q, w_q) = (d[0], d[2], d[3]);
        let (c_out, out_h, out_w) = (od[1], od[2], od[3]);
        let in_buf = in_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda pixel_shuffle: in non-cuda"))?;
        let ctx = in_buf.device().clone();
        let ord = in_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::ops::conv::layout::upsample::Upsample2xKernels::for_context(&ctx)?;
        let in_slice = in_buf.slice();
        let in_off = in_lo.byte_offset();
        let bias_arg = match bias {
            Some((b_st, b_lo)) => {
                let b_buf = b_st
                    .as_cuda()
                    .ok_or(SynaptixError::Unsupported("cuda pixel_shuffle: bias non-cuda"))?;
                Some((b_buf.slice(), b_lo.byte_offset()))
            }
            None => None,
        };
        let out_buf = out_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda pixel_shuffle: out non-cuda"))?;
        crate::ops::conv::layout::upsample::run_pixel_shuffle_crop_bias_u8(
            &kernels,
            &stream,
            in_slice,
            in_off,
            bias_arg,
            out_buf.slice_mut(),
            0,
            b as u32,
            c_out as u32,
            stride.0 as u32,
            stride.1 as u32,
            h_q as u32,
            w_q as u32,
            pad.0 as u32,
            pad.1 as u32,
            out_h as u32,
            out_w as u32,
            dtype,
        )
    }

    pub(super) fn reduce_impl(
        &self,
        op: ReduceOp,
        src: (&Storage, &Layout),
        dst: (&mut Storage, &Layout),
        dims: &[usize],
        _stream: &Stream,
    ) -> Result<()> {
        let ctx = src
            .0
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda reduce: src non-cuda"))?
            .device()
            .clone();
        let kernels = crate::ops::reduction::reduce::ReduceKernels::for_context(&ctx)?;
        crate::ops::reduction::reduce::run_reduce(&kernels, op, src, dst, dims)
    }

}
