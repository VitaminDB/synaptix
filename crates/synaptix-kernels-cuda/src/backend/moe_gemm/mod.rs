use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};
use synaptix_core::stream::Stream;
use synaptix_core::tensor::layout::Layout;
use synaptix_core::tensor::storage::Storage;
use super::*;

impl CudaBackend {

    pub(super) fn nvfp4_gemv_a16_impl(&self, device: synaptix_core::device::Device, w: u64, s: u64, x: u64, out: u64, n: usize, k: usize, m: usize) -> Result<()> {
        let synaptix_core::device::Device::Cuda(ord) = device else {
            return Err(SynaptixError::Unsupported("nvfp4_gemv_a16: не CUDA"));
        };
        let ctx = synaptix_core::device::cuda::get(ord)?;
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kern = crate::models::qwen4::Qwen4DecodeKernels::for_context(&ctx)?;
        crate::models::qwen4::nvfp4_gemv_a16(&kern, &stream, w, s, x, out, n as u32, k as u32, m as u32)
    }

    pub(super) fn quant_gemv_batched_impl(
        &self,
        w_packed: &[&Storage],
        w_scales: &[Option<&Storage>],
        dtype: DType,
        x: &Storage,
        x_rows: &[usize],
        out: (&mut Storage, &Layout),
        n: usize,
        k: usize,
        _stream: &Stream,
    ) -> Result<()> {
        use cudarc::driver::DevicePtr;
        let (out_st, out_lo) = out;
        let experts = w_packed.len();
        if experts == 0 {
            return Ok(());
        }
        if w_scales.len() != experts || x_rows.len() != experts {
            return Err(SynaptixError::Unsupported("quant_gemv_batched: неровный батч"));
        }
        let bf16 = match out_lo.dtype() {
            DType::F16 => false,
            DType::BF16 => true,
            _ => return Err(SynaptixError::Unsupported("quant_gemv_batched: out только F16/BF16")),
        };
        let (ctx, stream) = ctx_stream_of(w_packed[0], "quant_gemv_batched")?;
        let kernels = if bf16 {
            crate::ops::quant::blockq::BlockqGemvKernels::for_context_bf16(&ctx)?
        } else {
            crate::ops::quant::blockq::BlockqGemvKernels::for_context(&ctx)?
        };
        let addr = |st: &Storage, what: &'static str| -> Result<u64> {
            let buf = st.as_cuda().ok_or(SynaptixError::Unsupported(what))?;
            let (ptr, _g) = buf.slice().device_ptr(&stream);
            Ok(ptr)
        };
        let mut wp = Vec::with_capacity(experts);
        let mut sp = Vec::with_capacity(experts);
        for (w, s) in w_packed.iter().zip(w_scales) {
            let a = addr(w, "quant_gemv_batched: вес не на карте")?;
            wp.push(a);
            sp.push(match s {
                Some(s) => addr(s, "quant_gemv_batched: масштабы не на карте")?,
                None => a,
            });
        }
        let x_base = addr(x, "quant_gemv_batched: активация не на карте")?;
        let xp: Vec<u64> = x_rows.iter().map(|r| x_base + (r * k * 2) as u64).collect();
        let out_base = {
            let buf = out_st.as_cuda().ok_or(SynaptixError::Unsupported("quant_gemv_batched: out не на карте"))?;
            let (ptr, _g) = buf.slice().device_ptr(&stream);
            ptr
        };
        let op: Vec<u64> = (0..experts).map(|e| out_base + (e * n * 2) as u64).collect();
        let tab = |v: &[u64]| -> Result<cudarc::driver::CudaSlice<u64>> {
            stream.clone_htod(v).map_err(|e| SynaptixError::Cuda(format!("quant_gemv_batched: таблица: {e:?}")))
        };
        let (dw, ds, dx, dout) = (tab(&wp)?, tab(&sp)?, tab(&xp)?, tab(&op)?);
        crate::ops::quant::blockq::blockq_gemv_batched(
            &kernels, &stream, dtype, &dw, &ds, &dx, &dout, experts as u32, n as u32, k as u32,
        )
    }

    pub(super) fn nvfp4_gemm_grouped_impl(
        &self,
        w_shuf: &[&Storage],
        w_scales: &[&Storage],
        x_packed: &Storage,
        x_scales: &Storage,
        row_off: &[u32],
        rows: &[u32],
        out: (&mut Storage, &Layout),
        n: usize,
        k: usize,
        _stream: &Stream,
    ) -> Result<()> {
        let (out_st, out_lo) = out;
        let groups = w_shuf.len();
        if groups == 0 {
            return Ok(());
        }
        if w_scales.len() != groups || row_off.len() != groups || rows.len() != groups {
            return Err(SynaptixError::Unsupported("nvfp4_gemm_grouped: неровные таблицы"));
        }
        let out_bf16 = match out_lo.dtype() {
            DType::BF16 => true,
            DType::F16 => false,
            _ => return Err(SynaptixError::Unsupported("nvfp4_gemm_grouped: out не F16/BF16")),
        };
        let first = w_shuf[0]
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("nvfp4_gemm_grouped: вес не на карте"))?;
        let ctx = first.device().clone();
        let ord = first.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = if out_bf16 {
            crate::ops::gemm::nvfp4::gemm::Nvfp4MmaGemmShufKernels::for_context_bf16(&ctx)?
        } else {
            crate::ops::gemm::nvfp4::gemm::Nvfp4MmaGemmShufKernels::for_context(&ctx)?
        };
        use cudarc::driver::DevicePtr;
        let addr = |st: &Storage, what: &'static str| -> Result<u64> {
            let buf = st.as_cuda().ok_or(SynaptixError::Unsupported(what))?;
            let (ptr, _guard) = buf.slice().device_ptr(&stream);
            Ok(ptr)
        };
        let mut table: Vec<u64> = Vec::with_capacity(3 * groups);
        for st in w_shuf {
            table.push(addr(st, "nvfp4_gemm_grouped: вес не на карте")?);
        }
        for st in w_scales {
            table.push(addr(st, "nvfp4_gemm_grouped: масштабы веса не на карте")?);
        }
        let mut max_rows = 0u32;
        for (off, r) in row_off.iter().zip(rows) {
            if off % 128 != 0 || r % 128 != 0 {
                return Err(SynaptixError::Unsupported("nvfp4_gemm_grouped: сегмент не кратен 128"));
            }
            max_rows = max_rows.max(*r);
            table.push(((*off as u64) << 32) | (*r as u64));
        }
        let table_dev = stream
            .memcpy_stod(&table)
            .map_err(|e| SynaptixError::Cuda(format!("nvfp4_gemm_grouped: таблица: {e:?}")))?;
        let px = x_packed
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("nvfp4_gemm_grouped: активация не на карте"))?;
        let sx = x_scales
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("nvfp4_gemm_grouped: масштабы активации не на карте"))?;
        let out_buf = out_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("nvfp4_gemm_grouped: out не на карте"))?;
        let numel = out_lo.numel();
        let mut out_view = unsafe { out_buf.slice_mut().transmute_mut::<half::f16>(numel) }
            .ok_or_else(|| SynaptixError::Cuda("nvfp4_gemm_grouped: transmute out".into()))?;
        crate::ops::gemm::nvfp4::gemm::nvfp4_mma_gemm_shuf_2dr_grouped_view(
            &kernels,
            &stream,
            &table_dev,
            px.slice(),
            sx.slice(),
            &mut out_view,
            n as u32,
            k as u32,
            groups as u32,
            max_rows,
        )
    }

    pub(super) fn nvfp4_gemv_batched_impl(
        &self,
        w_shuf: &[&Storage],
        w_scales: &[&Storage],
        x_packed: &[&Storage],
        x_scales: &[&Storage],
        x_rows: &[usize],
        out: (&mut Storage, &Layout),
        n: usize,
        k: usize,
        _stream: &Stream,
    ) -> Result<()> {
        let (out_st, out_lo) = out;
        let experts = w_shuf.len();
        if experts == 0 {
            return Ok(());
        }
        if out_lo.dtype() != DType::F16 {
            return Err(SynaptixError::Unsupported("nvfp4_gemv_batched: out должен быть F16"));
        }
        let first = w_shuf[0]
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("nvfp4_gemv_batched: вес не на карте"))?;
        let ctx = first.device().clone();
        let ord = first.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::ops::gemm::nvfp4::gemv::Nvfp4MmaGemvShufKernels::for_context(&ctx)?;

        use cudarc::driver::DevicePtr;
        let addr = |st: &Storage, what: &'static str| -> Result<u64> {
            let buf = st.as_cuda().ok_or(SynaptixError::Unsupported(what))?;
            let (ptr, _guard) = buf.slice().device_ptr(&stream);
            Ok(ptr)
        };
        let mut ptrs: Vec<Vec<u64>> = Vec::with_capacity(4);
        for (group, what) in [
            (w_shuf, "nvfp4_gemv_batched: вес не на карте"),
            (w_scales, "nvfp4_gemv_batched: масштабы веса не на карте"),
            (x_packed, "nvfp4_gemv_batched: активация не на карте"),
            (x_scales, "nvfp4_gemv_batched: масштабы активации не на карте"),
        ] {
            if group.len() != experts {
                return Err(SynaptixError::Unsupported("nvfp4_gemv_batched: неровный батч"));
            }
            ptrs.push(
                group
                    .iter()
                    .map(|st| addr(st, what))
                    .collect::<Result<Vec<u64>>>()?,
            );
        }
        if x_rows.len() != experts {
            return Err(SynaptixError::Unsupported("nvfp4_gemv_batched: неровный батч строк"));
        }

        for (ptr, row) in ptrs[2].iter_mut().zip(x_rows) {
            *ptr += (row * (k / 2)) as u64;
        }
        let dev_ptrs: Vec<cudarc::driver::CudaSlice<u64>> = ptrs
            .iter()
            .map(|v| {
                stream
                    .memcpy_stod(v)
                    .map_err(|e| SynaptixError::Cuda(format!("nvfp4_gemv_batched: адреса: {e:?}")))
            })
            .collect::<Result<Vec<_>>>()?;

        let offs: Vec<u32> = x_rows
            .iter()
            .map(|row| ((row % 32) * 16 + (row / 32) * 4) as u32)
            .collect();
        let offs_dev = stream
            .memcpy_stod(&offs)
            .map_err(|e| SynaptixError::Cuda(format!("nvfp4_gemv_batched: смещения: {e:?}")))?;

        let out_buf = out_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("nvfp4_gemv_batched: out не на карте"))?;
        let mut out_view = unsafe { out_buf.slice_mut().transmute_mut::<half::f16>(experts * n) }
            .ok_or_else(|| SynaptixError::Cuda("nvfp4_gemv_batched: transmute out→f16".into()))?;
        crate::ops::gemm::nvfp4::gemv::nvfp4_mma_gemv_shuf_f16_batched(
            &kernels,
            &stream,
            &dev_ptrs[0],
            &dev_ptrs[1],
            &dev_ptrs[2],
            &dev_ptrs[3],
            &offs_dev,
            &mut out_view,
            n as u32,
            k as u32,
            experts as u32,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn quant_gemm_grouped_impl(
        &self,
        w_table: &Storage,
        s_table: &Storage,
        dtype: DType,
        segments: &[(u32, u32, u32)],
        x: &Storage,
        x_len: usize,
        x_rows: Option<&Storage>,
        out: (&mut Storage, &Layout),
        n: usize,
        k: usize,
        experts: usize,
        prefer_fp8: bool,
        _stream: &Stream,
    ) -> Result<()> {
        let (out_st, out_lo) = out;
        let r_total = segments.iter().map(|s| s.2 as usize).max().unwrap_or(0);
        let bf16 = match out_lo.dtype() {
            DType::F16 => false,
            DType::BF16 => true,
            _ => return Err(SynaptixError::Unsupported("quant_gemm_grouped: out только F16/BF16")),
        };
        if segments.iter().any(|(e, s, t)| *e as usize >= experts || s > t) {
            return Err(SynaptixError::Unsupported("quant_gemm_grouped: сегмент вне таблицы"));
        }
        let err = |what: &'static str| SynaptixError::Unsupported(what);
        let wt = w_table.as_cuda().ok_or(err("quant_gemm_grouped: таблица не на карте"))?;
        let ctx = wt.device().clone();
        let stream = synaptix_core::device::cuda::default_stream(wt.ordinal())?;
        let fp8 = prefer_fp8 && crate::runtime::caps::DeviceCaps::for_context(&ctx).fp8_mma();
        let bm = if fp8 { crate::ops::quant::blockq::gg8_bm(segments) } else { crate::ops::quant::blockq::GG_BM };
        let tiles = crate::ops::quant::blockq::grouped_tiles(segments, bm);
        if tiles.is_empty() {
            return Ok(());
        }
        let st = s_table.as_cuda().ok_or(err("quant_gemm_grouped: масштабы таблицы не на карте"))?;
        let xb = x.as_cuda().ok_or(err("quant_gemm_grouped: активация не на карте"))?;
        let ob = out_st.as_cuda_mut().ok_or(err("quant_gemm_grouped: out не на карте"))?;
        let wt_view = unsafe { wt.slice().transmute::<u64>(experts) }
            .ok_or_else(|| SynaptixError::Cuda("quant_gemm_grouped: transmute таблицы".into()))?;
        let st_view = unsafe { st.slice().transmute::<u64>(experts) }
            .ok_or_else(|| SynaptixError::Cuda("quant_gemm_grouped: transmute масштабов".into()))?;
        let dev_tiles = stream
            .clone_htod(&tiles)
            .map_err(|e| SynaptixError::Cuda(format!("quant_gemm_grouped: тайлы: {e:?}")))?;
        let rows_view = match x_rows {
            Some(r) => {
                let rb = r.as_cuda().ok_or(err("quant_gemm_grouped: индексы строк не на карте"))?;
                Some(
                    unsafe { rb.slice().transmute::<u32>(r_total) }
                        .ok_or_else(|| SynaptixError::Cuda("quant_gemm_grouped: transmute индексов".into()))?,
                )
            }
            None => None,
        };
        if fp8 {

            let kernel = crate::ops::quant::blockq::GroupedGemmFp8Kernel::for_context(&ctx, dtype, bf16, bm)?;
            let qk = if bf16 {
                crate::ops::quant::mxfp8::Mxfp8QuantKernels::for_context_bf16(&ctx)?
            } else {
                crate::ops::quant::mxfp8::Mxfp8QuantKernels::for_context(&ctx)?
            };
            let n_el = x_len * k;
            let x_view = unsafe { xb.slice().transmute::<half::f16>(n_el) }
                .ok_or_else(|| SynaptixError::Cuda("quant_gemm_grouped: transmute x".into()))?;
            let mut xq = unsafe { stream.alloc::<u8>(n_el.max(1)) }
                .map_err(|e| SynaptixError::Cuda(format!("quant_gemm_grouped: буфер кванта: {e:?}")))?;
            let mut xs = unsafe { stream.alloc::<u8>((n_el / 32).max(1)) }
                .map_err(|e| SynaptixError::Cuda(format!("quant_gemm_grouped: буфер масштабов: {e:?}")))?;
            crate::ops::quant::mxfp8::mxfp8_quant_natural(&qk, &stream, &x_view, &mut xq, &mut xs, x_len as u32, k as u32)?;
            return crate::ops::quant::blockq::blockq_gemm_grouped_fp8(
                &kernel,
                &stream,
                dtype,
                &wt_view,
                &st_view,
                &dev_tiles,
                (tiles.len() / 4) as u32,
                &xq.slice(..),
                &xs.slice(..),
                rows_view.as_ref(),
                &mut ob.slice_mut().slice_mut(..),
                n as u32,
                k as u32,
            );
        }
        let kernel = crate::ops::quant::blockq::GroupedGemmKernel::for_context(&ctx, dtype, bf16)?;
        crate::ops::quant::blockq::blockq_gemm_grouped(
            &kernel,
            &stream,
            dtype,
            &wt_view,
            &st_view,
            &dev_tiles,
            (tiles.len() / 4) as u32,
            &xb.slice().slice(..),
            rows_view.as_ref(),
            &mut ob.slice_mut().slice_mut(..),
            n as u32,
            k as u32,
        )
    }

    pub(super) fn quant_gemv_indexed_impl(
        &self,
        w_table: &Storage,
        s_table: &Storage,
        dtype: DType,
        idx: (&Storage, &Layout),
        x: &Storage,
        out: (&mut Storage, &Layout),
        n: usize,
        k: usize,
        experts: usize,
        pairs: usize,
        rows_per_pair: bool,
        _stream: &Stream,
    ) -> Result<()> {
        let (idx_st, idx_lo) = idx;
        let (out_st, out_lo) = out;
        if idx_lo.dtype() != DType::U32 {
            return Err(SynaptixError::Unsupported("quant_gemv_indexed: idx должен быть U32"));
        }
        if matches!(dtype, DType::BF16 | DType::F16) {
            if out_lo.dtype() != dtype {
                return Err(SynaptixError::Unsupported("plain_gemv_indexed: тип выхода ≠ тип весов"));
            }
            let (ctx, stream) = super::ctx_stream_of(w_table, "plain_gemv_indexed")?;
            let kern = crate::ops::moe::plain_gemv::PlainGemvKernels::for_context(&ctx)?;
            return crate::ops::moe::plain_gemv::plain_gemv_indexed(
                &kern,
                &stream,
                dtype == DType::BF16,
                super::dptr(w_table, 0, "plain_gemv_indexed: таблица")?,
                super::dptr(idx_st, idx_lo.byte_offset(), "plain_gemv_indexed: idx")?,
                super::dptr(x, 0, "plain_gemv_indexed: x")?,
                super::dptr(out_st, out_lo.byte_offset(), "plain_gemv_indexed: out")?,
                experts as u32,
                pairs as u32,
                n as u32,
                k as u32,
                rows_per_pair,
            );
        }
        let bf16 = match out_lo.dtype() {
            DType::F16 => false,
            DType::BF16 => true,
            _ => return Err(SynaptixError::Unsupported("quant_gemv_indexed: out только F16/BF16")),
        };
        if pairs == 0 {
            return Ok(());
        }
        let err = |what: &'static str| SynaptixError::Unsupported(what);
        let wt = w_table.as_cuda().ok_or(err("quant_gemv_indexed: таблица не на карте"))?;
        let ctx = wt.device().clone();
        let stream = synaptix_core::device::cuda::default_stream(wt.ordinal())?;
        let kernels = if bf16 {
            crate::ops::quant::blockq::BlockqGemvKernels::for_context_bf16(&ctx)?
        } else {
            crate::ops::quant::blockq::BlockqGemvKernels::for_context(&ctx)?
        };
        let st = s_table.as_cuda().ok_or(err("quant_gemv_indexed: масштабы таблицы не на карте"))?;
        let ib = idx_st.as_cuda().ok_or(err("quant_gemv_indexed: idx не на карте"))?;
        let xb = x.as_cuda().ok_or(err("quant_gemv_indexed: активация не на карте"))?;
        let ob = out_st.as_cuda_mut().ok_or(err("quant_gemv_indexed: out не на карте"))?;
        let wt_view = unsafe { wt.slice().transmute::<u64>(experts) }
            .ok_or_else(|| SynaptixError::Cuda("quant_gemv_indexed: transmute таблицы".into()))?;
        let st_view = unsafe { st.slice().transmute::<u64>(experts) }
            .ok_or_else(|| SynaptixError::Cuda("quant_gemv_indexed: transmute масштабов".into()))?;
        let idx_view = unsafe { ib.slice().transmute::<u32>(pairs) }
            .ok_or_else(|| SynaptixError::Cuda("quant_gemv_indexed: transmute idx".into()))?;
        crate::ops::quant::blockq::blockq_gemv_indexed(
            &kernels,
            &stream,
            dtype,
            &wt_view,
            &st_view,
            &idx_view,
            &xb.slice().slice(..),
            &mut ob.slice_mut().slice_mut(..),
            experts as u32,
            pairs as u32,
            n as u32,
            k as u32,
            rows_per_pair,
        )
    }

    pub(super) fn nvfp4_gemv_indexed_impl(
        &self,
        w_table: &Storage,
        s_table: &Storage,
        idx: (&Storage, &Layout),
        x_packed: &Storage,
        x_scales: &Storage,
        out: (&mut Storage, &Layout),
        n: usize,
        k: usize,
        experts: usize,
        pairs: usize,
        rows_per_pair: bool,
        _stream: &Stream,
    ) -> Result<()> {
        use cudarc::driver::DevicePtr;
        let (idx_st, idx_lo) = idx;
        let (out_st, out_lo) = out;
        if idx_lo.dtype() != DType::U32 {
            return Err(SynaptixError::Unsupported("nvfp4_gemv_indexed: idx должен быть U32"));
        }
        if out_lo.dtype() != DType::F16 {
            return Err(SynaptixError::Unsupported("nvfp4_gemv_indexed: out должен быть F16"));
        }
        if pairs == 0 {
            return Ok(());
        }
        let wt = w_table
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("nvfp4_gemv_indexed: таблица не на карте"))?;
        let ctx = wt.device().clone();
        let ord = wt.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::ops::gemm::nvfp4::gemv::Nvfp4MmaGemvShufKernels::for_context(&ctx)?;

        let st_buf = s_table
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("nvfp4_gemv_indexed: масштабы таблицы не на карте"))?;
        let idx_buf = idx_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("nvfp4_gemv_indexed: idx не на карте"))?;
        let xp_buf = x_packed
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("nvfp4_gemv_indexed: активация не на карте"))?;
        let xs_buf = x_scales
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("nvfp4_gemv_indexed: масштабы активации не на карте"))?;
        let (xp_base, _g1) = xp_buf.slice().device_ptr(&stream);
        let (xs_base, _g2) = xs_buf.slice().device_ptr(&stream);

        let mut w_out = unsafe { stream.alloc::<u64>(pairs) }
            .map_err(|e| SynaptixError::Cuda(format!("nvfp4_gemv_indexed: скретч: {e:?}")))?;
        let mut s_out = unsafe { stream.alloc::<u64>(pairs) }
            .map_err(|e| SynaptixError::Cuda(format!("nvfp4_gemv_indexed: скретч: {e:?}")))?;
        let mut xp_out = unsafe { stream.alloc::<u64>(pairs) }
            .map_err(|e| SynaptixError::Cuda(format!("nvfp4_gemv_indexed: скретч: {e:?}")))?;
        let mut xs_out = unsafe { stream.alloc::<u64>(pairs) }
            .map_err(|e| SynaptixError::Cuda(format!("nvfp4_gemv_indexed: скретч: {e:?}")))?;
        let mut off_out = unsafe { stream.alloc::<u32>(pairs) }
            .map_err(|e| SynaptixError::Cuda(format!("nvfp4_gemv_indexed: скретч: {e:?}")))?;

        let wt_view = unsafe { wt.slice().transmute::<u64>(experts) }
            .ok_or_else(|| SynaptixError::Cuda("nvfp4_gemv_indexed: transmute таблицы".into()))?;
        let st_view = unsafe { st_buf.slice().transmute::<u64>(experts) }
            .ok_or_else(|| SynaptixError::Cuda("nvfp4_gemv_indexed: transmute масштабов".into()))?;
        let idx_view = unsafe { idx_buf.slice().transmute::<u32>(pairs) }
            .ok_or_else(|| SynaptixError::Cuda("nvfp4_gemv_indexed: transmute idx".into()))?;
        crate::ops::gemm::nvfp4::gemv::nvfp4_expert_ptr_gather(
            &kernels,
            &stream,
            &wt_view,
            &st_view,
            &idx_view,
            &mut w_out.slice_mut(..),
            &mut s_out.slice_mut(..),
            &mut xp_out.slice_mut(..),
            &mut xs_out.slice_mut(..),
            &mut off_out.slice_mut(..),
            xp_base,
            xs_base,
            experts as u32,
            pairs as u32,
            rows_per_pair,
            (k / 2) as u32,
        )?;

        let out_buf = out_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("nvfp4_gemv_indexed: out не на карте"))?;
        let mut out_view = unsafe { out_buf.slice_mut().transmute_mut::<half::f16>(pairs * n) }
            .ok_or_else(|| SynaptixError::Cuda("nvfp4_gemv_indexed: transmute out→f16".into()))?;
        crate::ops::gemm::nvfp4::gemv::nvfp4_mma_gemv_shuf_f16_batched_views(
            &kernels,
            &stream,
            &w_out.slice(..),
            &s_out.slice(..),
            &xp_out.slice(..),
            &xs_out.slice(..),
            &off_out.slice(..),
            &mut out_view,
            n as u32,
            k as u32,
            pairs as u32,
        )
    }

    pub(super) fn quant_gemv_grouped_impl(
        &self,
        groups: &[(&Storage, Option<&Storage>, usize)],
        dtype: DType,
        k: usize,
        x: (&Storage, usize),
        out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        use crate::ops::quant::blockq::{self as bq, GemvGroupPtr};
        let (out_st, out_lo) = out;
        let bf16 = match out_lo.dtype() {
            DType::F16 => false,
            DType::BF16 => true,
            _ => return Err(SynaptixError::Unsupported("quant_gemv_grouped: out только F16/BF16")),
        };
        let first = groups.first().ok_or(SynaptixError::Unsupported("quant_gemv_grouped: пусто"))?;
        let (ctx, stream) = ctx_stream_of(first.0, "quant_gemv_grouped")?;
        let kernels = if bf16 {
            bq::BlockqGemvKernels::for_context_bf16(&ctx)?
        } else {
            bq::BlockqGemvKernels::for_context(&ctx)?
        };
        let mut ptrs = Vec::with_capacity(groups.len());
        for (w, sc, n) in groups {
            let wp = dptr(w, 0, "quant_gemv_grouped: вес")?;
            let sp = match sc {
                Some(s) => dptr(s, 0, "quant_gemv_grouped: масштабы")?,
                None => wp,
            };
            ptrs.push(GemvGroupPtr { w: wp, s: sp, n: *n as u32 });
        }
        bq::blockq_gemv_grouped(
            &kernels,
            &stream,
            dtype,
            &ptrs,
            dptr(x.0, x.1, "quant_gemv_grouped: x")?,
            dptr(out_st, 0, "quant_gemv_grouped: out")?,
            k as u32,
        )
    }

    pub(super) fn quant_gemv_indexed_acc_impl(
        &self,
        w_table: &Storage,
        s_table: &Storage,
        dtype: DType,
        idx: &Storage,
        pw: &Storage,
        x: (&Storage, DType),
        acc: &mut Storage,
        n: usize,
        k: usize,
        experts: usize,
        pairs: usize,
        rows_per_pair: bool,
        _stream: &Stream,
    ) -> Result<()> {
        use crate::ops::quant::blockq as bq;
        let bf16 = match x.1 {
            DType::F16 => false,
            DType::BF16 => true,
            _ => return Err(SynaptixError::Unsupported("quant_gemv_indexed_acc: x только F16/BF16")),
        };
        let (ctx, stream) = ctx_stream_of(w_table, "quant_gemv_indexed_acc")?;
        if matches!(dtype, DType::BF16 | DType::F16) {
            if x.1 != dtype {
                return Err(SynaptixError::Unsupported("plain_gemv_indexed_acc: тип активации ≠ тип весов"));
            }
            let kern = crate::ops::moe::plain_gemv::PlainGemvKernels::for_context(&ctx)?;
            return crate::ops::moe::plain_gemv::plain_gemv_indexed_acc(
                &kern,
                &stream,
                bf16,
                dptr(w_table, 0, "plain_gemv_indexed_acc: таблица")?,
                dptr(idx, 0, "plain_gemv_indexed_acc: idx")?,
                dptr(pw, 0, "plain_gemv_indexed_acc: веса пар")?,
                dptr(x.0, 0, "plain_gemv_indexed_acc: x")?,
                dptr(acc, 0, "plain_gemv_indexed_acc: acc")?,
                experts as u32,
                pairs as u32,
                n as u32,
                k as u32,
                rows_per_pair,
            );
        }
        let kernels = if bf16 {
            bq::BlockqGemvKernels::for_context_bf16(&ctx)?
        } else {
            bq::BlockqGemvKernels::for_context(&ctx)?
        };
        bq::blockq_gemv_indexed_acc(
            &kernels,
            &stream,
            dtype,
            dptr(w_table, 0, "quant_gemv_indexed_acc: таблица")?,
            dptr(s_table, 0, "quant_gemv_indexed_acc: масштабы")?,
            dptr(idx, 0, "quant_gemv_indexed_acc: idx")?,
            dptr(pw, 0, "quant_gemv_indexed_acc: веса пар")?,
            dptr(x.0, 0, "quant_gemv_indexed_acc: x")?,
            dptr(acc, 0, "quant_gemv_indexed_acc: acc")?,
            experts as u32,
            pairs as u32,
            n as u32,
            k as u32,
            rows_per_pair,
        )
    }

    pub(super) fn quant_gemv_indexed_swiglu_impl(
        &self,
        w_table: &Storage,
        s_table: &Storage,
        dtype: DType,
        idx: (&Storage, &Layout),
        x: (&Storage, DType),
        out: (&mut Storage, &Layout),
        inter: usize,
        k: usize,
        experts: usize,
        pairs: usize,
        rows_per_pair: bool,
        _stream: &Stream,
    ) -> Result<()> {
        use crate::ops::quant::blockq as bq;
        if !matches!(dtype, DType::Ggml(synaptix_core::quant::ggml::GgmlType::Iq3S128)) {
            return Err(SynaptixError::Unsupported("quant_gemv_indexed_swiglu: только IQ3_S-128"));
        }
        let bf16 = match x.1 {
            DType::F16 => false,
            DType::BF16 => true,
            _ => return Err(SynaptixError::Unsupported("quant_gemv_indexed_swiglu: x только F16/BF16")),
        };
        let (ctx, stream) = ctx_stream_of(w_table, "quant_gemv_indexed_swiglu")?;
        let kernels = if bf16 {
            bq::BlockqGemvKernels::for_context_bf16(&ctx)?
        } else {
            bq::BlockqGemvKernels::for_context(&ctx)?
        };
        bq::blockq_gemv_indexed_swiglu(
            &kernels,
            &stream,
            dtype,
            dptr(w_table, 0, "quant_gemv_indexed_swiglu: таблица")?,
            dptr(s_table, 0, "quant_gemv_indexed_swiglu: масштабы")?,
            dptr(idx.0, 0, "quant_gemv_indexed_swiglu: idx")?,
            dptr(x.0, 0, "quant_gemv_indexed_swiglu: x")?,
            dptr(out.0, 0, "quant_gemv_indexed_swiglu: out")?,
            experts as u32,
            pairs as u32,
            inter as u32,
            k as u32,
            rows_per_pair,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn quant_gemv_indexed_relu2c_impl(
        &self,
        w_table: &Storage,
        s_table: &Storage,
        dtype: DType,
        idx: (&Storage, &Layout),
        x: (&Storage, DType),
        out: (&mut Storage, &Layout),
        n: usize,
        k: usize,
        experts: usize,
        pairs: usize,
        rows_per_pair: bool,
        lim: f32,
        _stream: &Stream,
    ) -> Result<()> {
        use crate::ops::quant::blockq as bq;
        if !matches!(dtype, DType::Ggml(synaptix_core::quant::ggml::GgmlType::Mxfp4)) {
            return Err(SynaptixError::Unsupported("quant_gemv_indexed_relu2c: только MXFP4"));
        }
        let bf16 = match x.1 {
            DType::F16 => false,
            DType::BF16 => true,
            _ => return Err(SynaptixError::Unsupported("quant_gemv_indexed_relu2c: x только F16/BF16")),
        };
        let (ctx, stream) = ctx_stream_of(w_table, "quant_gemv_indexed_relu2c")?;
        let kernels = if bf16 {
            bq::BlockqGemvKernels::for_context_bf16(&ctx)?
        } else {
            bq::BlockqGemvKernels::for_context(&ctx)?
        };
        bq::blockq_gemv_indexed_relu2c(
            &kernels,
            &stream,
            dtype,
            dptr(w_table, 0, "quant_gemv_indexed_relu2c: таблица")?,
            dptr(s_table, 0, "quant_gemv_indexed_relu2c: масштабы")?,
            dptr(idx.0, 0, "quant_gemv_indexed_relu2c: idx")?,
            dptr(x.0, 0, "quant_gemv_indexed_relu2c: x")?,
            dptr(out.0, 0, "quant_gemv_indexed_relu2c: out")?,
            experts as u32,
            pairs as u32,
            n as u32,
            k as u32,
            rows_per_pair,
            lim,
        )
    }

}
