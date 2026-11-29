use std::sync::Arc;
use once_cell::sync::OnceCell;
use synaptix_core::backend::{Backend, BinaryOp, ReduceOp, UnaryOp};
use synaptix_core::device::{Device, DeviceKind};
use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};
use synaptix_core::stream::Stream;
use synaptix_core::tensor::layout::Layout;
use synaptix_core::tensor::quant::QuantWeight;
use synaptix_core::tensor::storage::{CudaBuf, Storage};

pub struct CudaBackend;

static CUDA_BACKEND: OnceCell<CudaBackend> = OnceCell::new();

pub fn cuda_backend() -> &'static dyn Backend {
    CUDA_BACKEND.get_or_init(|| CudaBackend)
}

pub fn ensure_registered() {
    synaptix_core::backend::registry::register_backend(DeviceKind::Cuda, cuda_backend());
}


fn nvfp4_weight_only() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| matches!(std::env::var("SYNAPTIX_NVFP4_WO").as_deref(), Ok("1")))
}

/// Квант-формат `dtype` исполняется на карте буфера `st` нативно (тензорными
/// ядрами)? Иначе `Unsupported(what)`: производители пред-квантованных
/// активаций и перемешанных копий возвращают его, и модель идёт обычным
/// путём `forward` → `linear_quant` → деквант-обход.
fn require_quant_native(st: &Storage, dtype: DType, what: &'static str) -> Result<()> {
    let buf = st.as_cuda().ok_or(SynaptixError::Unsupported(what))?;
    if crate::caps::DeviceCaps::for_context(buf.device()).quant_native(dtype) {
        Ok(())
    } else {
        Err(SynaptixError::Unsupported(what))
    }
}

fn stream_is_capturing(stream: &std::sync::Arc<cudarc::driver::CudaStream>) -> bool {
    matches!(
        stream.capture_status(),
        Ok(cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE)
    )
}

/// Попросить отдаваемые кэши (кэш экспертов MoE) освободить место под
/// аллокацию, которой не хватило памяти. Со второй попытки: первая — это
/// обычный sync+trim, он лечит фрагментацию, а тут уже живая память.
///
/// Меньше полугигабайта просить бессмысленно: пул возвращает драйверу целыми
/// сегментами.
fn ask_caches(device: Device, attempt: u32, n_bytes: usize) {
    const MIN_RECLAIM: usize = 512 * 1024 * 1024;
    if attempt == 0 {
        return;
    }
    let ask = n_bytes.max(MIN_RECLAIM).saturating_mul(attempt as usize);
    synaptix_core::memory::reclaim::reclaim(device, ask);
}


/// Device-адрес буфера плюс байтовое смещение — для слитых ядер декода, чьи
/// многочисленные необязательные входы удобнее передавать числами.
fn dptr(st: &Storage, off: usize, what: &str) -> Result<u64> {
    let a = st
        .device_address()
        .ok_or_else(|| SynaptixError::Cuda(format!("{what}: буфер не на карте")))?;
    Ok(a + off as u64)
}

fn dptr_opt(st: Option<&Storage>, what: &str) -> Result<u64> {
    match st {
        Some(s) => dptr(s, 0, what),
        None => Ok(0),
    }
}

/// Контекст и default-поток устройства, где лежит буфер.
fn ctx_stream_of(
    st: &Storage,
    what: &str,
) -> Result<(Arc<cudarc::driver::CudaContext>, Arc<cudarc::driver::CudaStream>)> {
    let buf = st
        .as_cuda()
        .ok_or_else(|| SynaptixError::Cuda(format!("{what}: буфер не на карте")))?;
    let ord = buf.ordinal();
    Ok((synaptix_core::device::cuda::get(ord)?, synaptix_core::device::cuda::default_stream(ord)?))
}

/// `act(gate)·up` → NVFP4 одним ядром: `act` 0 — silu, 1 — gelu_tanh.
#[allow(clippy::too_many_arguments)]
fn act_mul_quant_nvfp4_cuda(
    x: (&Storage, &Layout),
    packed_out: (&mut Storage, &Layout),
    scales_out: (&mut Storage, &Layout),
    m: usize,
    k: usize,
    inv_pre: f32,
    act: u32,
    _stream: &Stream,
) -> Result<()> {
    {
        let (x_st, x_lo) = x;
        if !x_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let x_buf = x_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("silu_mul_quant_nvfp4: x non-cuda"))?;
        let ord = x_buf.ordinal();
        let ctx = synaptix_core::device::cuda::get(ord)?;
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let quant_k = match x_lo.dtype() {
            DType::F16 => crate::elementwise::quant::Nvfp4QuantKernels::for_context(&ctx)?,
            DType::BF16 => crate::elementwise::quant::Nvfp4QuantKernels::for_context_bf16(&ctx)?,
            _ => return Err(SynaptixError::Unsupported("silu_mul_quant_nvfp4: dtype")),
        };
        let p_buf = packed_out
            .0
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("silu_mul_quant_nvfp4: packed non-cuda"))?;
        let p_slice = p_buf.slice_mut();
        let s_buf = scales_out
            .0
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("silu_mul_quant_nvfp4: scales non-cuda"))?;
        crate::elementwise::quant::silu_mul_quantize_nvfp4_u8(
            &quant_k,
            &stream,
            x_buf.slice(),
            x_lo.byte_offset(),
            p_slice,
            s_buf.slice_mut(),
            m as u32,
            k as u32,
            inv_pre,
            act,
        )
    }
}

impl Backend for CudaBackend {
    fn device_kind(&self) -> Device {
        Device::Cuda(0)
    }

    fn quant_native(&self, dtype: DType, device: Device) -> bool {
        match device {
            Device::Cuda(ord) => crate::caps::DeviceCaps::for_ordinal(ord)
                .map(|c| c.quant_native(dtype))
                .unwrap_or(false),
            _ => false,
        }
    }

    fn alloc_zeros(&self, n_bytes: usize, device: Device) -> Result<Storage> {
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
                if std::env::var("SYN_CAPTURE_BT").is_ok() {
                    eprintln!("[CAPTURE_BT] backend alloc_zeros({n_bytes}): {e:?}\n{}",
                        std::backtrace::Backtrace::force_capture());
                }
                return Err(SynaptixError::Cuda(format!(
                    "alloc_zeros({n_bytes}) под graph capture: {e:?}"
                )));
            }
            Err(_) => {
                // OOM: пул async-аллокатора держит освобождённые блоки (фрагментация)
                // — вернуть их драйверу (cuMemPoolTrimTo→0) и повторить. Спасает
                // загрузку/prefill 27B на грани 24GB. ВАЖНО: сперва sync ВСЕХ
                // стримов (default+alloc+loader) — cuMemFreeAsync исполняется в
                // порядке СВОЕГО стрима, до sync trim pending-frees не видит.
                let _ = synaptix_core::device::cuda::synchronize_all(ord);
                let _ = synaptix_core::memory::cuda_pool::trim_pools_on_oom(ord);
                {
                    // Ретраи с эскалацией: фрагментация транзиентна (соседние
                    // frees на стримах подходят с задержкой) — sync+trim+пауза
                    // до 5 заходов пробивают почти любую "дырку".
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

    fn alloc_uninit(&self, n_bytes: usize, device: Device) -> Result<Storage> {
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
                // см. alloc_zeros: sync ВСЕХ стримов до trim, иначе pending-frees не видны
                let _ = synaptix_core::device::cuda::synchronize_all(ord);
                let _ = synaptix_core::memory::cuda_pool::trim_pools_on_oom(ord);
                {
                    // ретраи с эскалацией — см. alloc_zeros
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

    fn copy(
        &self,
        src: (&Storage, &Layout),
        dst: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        let src_lo = src.1;
        let dst_lo = dst.1;
        // Быстрый путь: плотные шаги src (включая `narrow(0, off, n)` с ненулевым
        // offset и любые типы вроде I32/U8) + contiguous dst → raw dtod memcpy по
        // точному байтовому диапазону без запуска `unary_rows_*`.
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
        // Общий путь (используется `Tensor::contiguous()` на permuted/narrowed
        // тензорах): strided gather из src → contiguous write в dst. dst обязан
        // быть contiguous. Реализован через identity-unary kernel, который
        // читает по strides и пишет линейно.
        //
        // Именно identity, а не affine `x*1+0`: по IEEE `-0.0 * 1 + 0 = +0.0`,
        // и копия молча теряла знак нуля. Веса от этого меняются на один
        // бит — но и `contiguous()` перестаёт быть копией, и упакованный при
        // сборке бандла квант расходится с квантом, посчитанным на лету.
        if !dst_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let ctx = src
            .0
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda copy: src non-cuda"))?
            .device()
            .clone();
        let kernels = crate::kernels::elementwise::ElementwiseKernels::for_context(&ctx)?;
        crate::kernels::elementwise::run_unary(&kernels, UnaryOp::Identity, src, dst)
    }

    fn cast(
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
        let kernels = crate::kernels::elementwise::ElementwiseKernels::for_context(&ctx)?;
        crate::kernels::elementwise::run_cast(&kernels, src, dst)
    }

    fn unary(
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
        let kernels = crate::kernels::elementwise::ElementwiseKernels::for_context(&ctx)?;
        crate::kernels::elementwise::run_unary(&kernels, op, src, dst)
    }

    fn binary(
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
        let kernels = crate::kernels::elementwise::ElementwiseKernels::for_context(&ctx)?;
        crate::kernels::elementwise::run_binary(&kernels, op, a, b, dst)
    }

    fn ternary_fused(
        &self,
        kind: u8,
        x: (&Storage, &Layout),
        b: (&Storage, &Layout),
        c: (&Storage, &Layout),
        dst: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        use crate::kernels::elementwise::TernaryFusedKind;
        let ctx =
            x.0.as_cuda()
                .ok_or(SynaptixError::Unsupported("ternary fused: x non-cuda"))?
                .device()
                .clone();
        let kernels = crate::kernels::elementwise::ElementwiseKernels::for_context(&ctx)?;
        let k = match kind {
            0 => TernaryFusedKind::FmaFlat,
            1 => TernaryFusedKind::FmaRowb,
            2 => TernaryFusedKind::ModRowb,
            3 => TernaryFusedKind::ModFlat,
            _ => return Err(SynaptixError::Unsupported("ternary fused: kind")),
        };
        crate::kernels::elementwise::run_ternary_fused(&kernels, k, x, b, c, dst)
    }

    fn hadamard_block(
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
        let kernels = crate::elementwise::hadamard::HadamardKernels::for_context(&ctx)?;
        crate::elementwise::hadamard::run_hadamard_block(
            &kernels,
            &cu_stream,
            x,
            signs,
            dst,
            block_size,
            inverse,
        )
    }

    fn matmul(
        &self,
        lhs: (&Storage, &Layout),
        rhs: (&Storage, &Layout),
        dst: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        let (a_st, a_lo) = lhs;
        let (b_st, b_lo) = rhs;
        let (dst_st, _dst_lo) = dst;
        if !a_lo.is_contiguous() || !b_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let dtype = a_lo.dtype();
        let a_dims = a_lo.dims();
        let b_dims = b_lo.dims();
        let m = a_dims[a_dims.len() - 2];
        let k = a_dims[a_dims.len() - 1];
        let n = b_dims[b_dims.len() - 1];
        let batch = a_lo.numel() / (m * k);
        let batch_b = b_lo.numel() / (k * n);
        let b_broadcast = batch_b == 1 && batch > 1;

        let a_buf = a_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("matmul: a non-cuda"))?;
        let b_buf = b_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("matmul: b non-cuda"))?;
        let dst_buf = dst_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("matmul: dst non-cuda"))?;

        // best_cu NN GEMM (float-acc WMMA): F16/BF16, любые M/N/K (K-tail + N-pad),
        // batched + broadcast-B. F32 → отдельная SIMT-ветка ниже.
        if matches!(dtype, DType::F16 | DType::BF16) {
            let ord = a_buf.ordinal();
            let ctx = a_buf.device().clone();
            let stream = synaptix_core::device::cuda::default_stream(ord)?;
            let kernels = crate::best_cu::gemm::gemm_f16::GemmF16Kernels::for_context(&ctx)?;
            return crate::best_cu::gemm::gemm_f16::gemm_nn_u8(
                &kernels,
                dtype,
                &stream,
                a_buf.slice(),
                b_buf.slice(),
                dst_buf.slice_mut(),
                m as u32,
                n as u32,
                k as u32,
                batch as u32,
                b_broadcast,
            );
        }
        // best_cu F32 NN GEMM (истинный f32 SIMT, любые M/N/K, batched + broadcast).
        if dtype == DType::F32 {
            let ord = a_buf.ordinal();
            let ctx = a_buf.device().clone();
            let stream = synaptix_core::device::cuda::default_stream(ord)?;
            let kernels = crate::best_cu::gemm::gemm_f32::GemmF32Kernels::for_context(&ctx)?;
            return crate::best_cu::gemm::gemm_f32::gemm_f32_nn_u8(
                &kernels,
                &stream,
                a_buf.slice(),
                b_buf.slice(),
                dst_buf.slice_mut(),
                m as u32,
                n as u32,
                k as u32,
                batch as u32,
                b_broadcast,
            );
        }

        // Dense matmul полностью покрыт best_cu выше (F16/BF16/F32, любые формы,
        // batched + broadcast). Остаток — неподдержанный dtype.
        let _ = (a_buf, b_buf, dst_buf, b_broadcast);
        Err(SynaptixError::Unsupported("dense matmul: dtype не поддержан (best_cu = F16/BF16/F32)"))
    }

    fn dwconv1d(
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
        let kernels = crate::kernels::dwconv1d::Dwconv1dKernels::for_context(&ctx)?;
        crate::kernels::dwconv1d::run_dwconv1d(&kernels, input, weight, bias, out, stride, padding, transpose)
    }

    fn linear_quant(
        &self,
        x: (&Storage, &Layout),
        w: &QuantWeight,
        out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        let (x_st, x_lo) = x;
        let (out_st, _out_lo) = out;
        if !x_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let x_buf = x_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("linear_quant: x non-cuda"))?;
        let ord = x_buf.ordinal();
        let ctx = synaptix_core::device::cuda::get(ord)?;
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let k = w.k();
        if k == 0 {
            return Err(SynaptixError::Unsupported("linear_quant: K=0"));
        }
        let m = (x_lo.numel() / k) as u32;
        let out_buf = out_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("linear_quant: out non-cuda"))?;

        let bf16 = x_lo.dtype() == DType::BF16;
        let caps = crate::caps::DeviceCaps::for_context(&ctx);
        // Нативные block-scale MMA ядра — только на Blackwell и только у
        // NVFP4/MXFP8; всё остальное (одноблобные форматы везде, NVFP4/MXFP8
        // без FP4 MMA) идёт портируемым путём: GEMV с деквантом в регистрах
        // на M ≤ 8, деквант полосами + плотный GEMM на префилле.
        if !caps.quant_native(w.dtype()) || w.dtype().is_block_quant() {
            return crate::gemm::dispatch::quant_linear_generic(
                &ctx,
                &stream,
                x_buf.slice(),
                out_buf.slice_mut(),
                w,
                m,
                bf16,
            );
        }
        match w.dtype() {
            DType::NVFP4 => {
                if !bf16 && nvfp4_weight_only() {
                    use half::f16;
                    let nn = w.n();
                    if k % 16 != 0 {
                        return Err(SynaptixError::Cuda(format!(
                            "linear_quant NVFP4 WO: K={k} должно быть кратно 16"
                        )));
                    }
                    let qk = crate::elementwise::quant::Nvfp4QuantKernels::for_context(&ctx)?;
                    let bk =
                        crate::best_cu::gemm::gemm_bf16::BestGemmBf16Kernels::for_context(&ctx)?;
                    let w_packed_arc = w.packed_arc().ok_or_else(|| {
                        SynaptixError::Cuda("linear_quant NVFP4 WO: packed W освобождён".into())
                    })?;
                    let w_packed = w_packed_arc
                        .as_cuda()
                        .ok_or(SynaptixError::Unsupported(
                            "linear_quant NVFP4 WO: packed W non-cuda",
                        ))?
                        .slice();
                    let w_scales = w
                        .scales()
                        .as_cuda()
                        .ok_or(SynaptixError::Unsupported(
                            "linear_quant NVFP4 WO: scales W non-cuda",
                        ))?
                        .slice();
                    let nk = nn * k;
                    let mut w_f16_u8 = stream.alloc_zeros::<u8>(nk * 2).map_err(|e| {
                        SynaptixError::Cuda(format!("linear_quant NVFP4 WO: alloc W f16: {e:?}"))
                    })?;
                    {
                        let mut w_view = unsafe { w_f16_u8.transmute_mut::<f16>(nk) }
                            .ok_or_else(|| {
                                SynaptixError::Cuda(
                                    "linear_quant NVFP4 WO: transmute W→f16".into(),
                                )
                            })?;
                        crate::elementwise::quant::nvfp4_dequant_f16(
                            &qk,
                            &stream,
                            w_packed,
                            w_scales,
                            &mut w_view,
                            nn as u32,
                            k as u32,
                        )?;
                    }
                    crate::best_cu::gemm::gemm_bf16::best_gemm_f16tn_linear_u8(
                        &bk,
                        &stream,
                        &w_f16_u8,
                        x_buf.slice(),
                        out_buf.slice_mut(),
                        nn as u32,
                        k as u32,
                        m,
                        None,
                        None,
                    )?;
                    return Ok(());
                }
                let (gemm_k, gemv_k, quant_k) = if bf16 {
                    (
                        crate::best_cu::gemm::gemm_nvfp4::Nvfp4MmaGemmShufKernels::for_context_bf16(&ctx)?,
                        crate::best_cu::gemv::gemv_nvfp4::Nvfp4MmaGemvShufKernels::for_context_bf16(&ctx)?,
                        crate::elementwise::quant::Nvfp4QuantKernels::for_context_bf16(&ctx)?,
                    )
                } else {
                    (
                        crate::best_cu::gemm::gemm_nvfp4::Nvfp4MmaGemmShufKernels::for_context(&ctx)?,
                        crate::best_cu::gemv::gemv_nvfp4::Nvfp4MmaGemvShufKernels::for_context(&ctx)?,
                        crate::elementwise::quant::Nvfp4QuantKernels::for_context(&ctx)?,
                    )
                };
                crate::gemm::dispatch::nvfp4_linear_f16(
                    &gemm_k,
                    &gemv_k,
                    &quant_k,
                    &ctx,
                    &stream,
                    ord,
                    x_buf.slice(),
                    out_buf.slice_mut(),
                    w,
                    m,
                    bf16,
                    None,
                )?;
                Ok(())
            }
            // MXFP8 (Blackwell-нативный block-scale FP8) — заменил per-tensor FP8.
            // W: e4m3 [N,K] (natural) + E8M0 natural scales [N,K/32].
            //   decode (M=1): квант x natural → gemv_mxfp8.
            //   prefill (M>1): деквант W→f16 → f16 TN-linear (out = x @ Wᵀ).
            // TODO(perf): для prefill подключить tiled gemm_mxfp8 (TMA+WS, бьёт large-M);
            // требует permuted (bm/bk) scales хранить рядом с natural.
            DType::MXFP8 => {
                use half::f16;
                // BF16-активация: декод (M=1) квантует и пишет выход прямо в
                // BF16-модулях; prefill (M>1) — tiled-GEMM с BF16-квантом и
                // BF16-выходом. Формы вне tiled-ядра для BF16 — `Unsupported`
                // (QLinear::forward берёт путь с cast'ом).
                let nn = w.n();
                if k % 32 != 0 {
                    return Err(SynaptixError::Cuda(format!(
                        "linear_quant MXFP8: K={k} должно быть кратно 32"
                    )));
                }
                let qk = if bf16 {
                    crate::elementwise::quant::Mxfp8QuantKernels::for_context_bf16(&ctx)?
                } else {
                    crate::elementwise::quant::Mxfp8QuantKernels::for_context(&ctx)?
                };
                let w_packed_arc = w.packed_arc().ok_or_else(|| {
                    SynaptixError::Cuda("linear_quant MXFP8: packed W освобождён".into())
                })?;
                let w_packed = w_packed_arc
                    .as_cuda()
                    .ok_or(SynaptixError::Unsupported(
                        "linear_quant MXFP8: packed W non-cuda",
                    ))?
                    .slice();
                let w_scales = w
                    .scales()
                    .as_cuda()
                    .ok_or(SynaptixError::Unsupported(
                        "linear_quant MXFP8: scales W non-cuda",
                    ))?
                    .slice();

                let mk = (m as usize) * k;
                let mn = (m as usize) * nn;
                // Декод и пара «токен + драфт» (до 4 строк), F16: вес читается
                // один раз на все строки, активация не квантуется — строка
                // считается одинаково в одиночном шаге и в паре, и точнее пути
                // с fp8-активацией. `SYN_MXFP8_GEMV_A16=0` — прежние пути.
                if m as usize <= 4 && !bf16 && mxfp8_gemv_a16_on() {
                    let gv = crate::best_cu::gemv::gemv_mxfp8::GemvMxfp8Kernels::for_context(&ctx)?;
                    let x_view = unsafe { x_buf.slice().transmute::<f16>(mk) }.ok_or_else(|| {
                        SynaptixError::Cuda("linear_quant MXFP8: transmute x→f16".into())
                    })?;
                    let mut out_view =
                        unsafe { out_buf.slice_mut().transmute_mut::<f16>(mn) }.ok_or_else(|| {
                            SynaptixError::Cuda("linear_quant MXFP8: transmute out→f16".into())
                        })?;
                    crate::best_cu::gemv::gemv_mxfp8::gemv_mxfp8_a16(
                        &gv, &stream, w_packed, w_scales, &x_view, &mut out_view, nn as u32, k as u32, m as u32,
                    )?;
                    return Ok(());
                }
                if m == 1 {
                    let gv = if bf16 {
                        crate::best_cu::gemv::gemv_mxfp8::GemvMxfp8Kernels::for_context_bf16(&ctx)?
                    } else {
                        crate::best_cu::gemv::gemv_mxfp8::GemvMxfp8Kernels::for_context(&ctx)?
                    };
                    let x_view = unsafe { x_buf.slice().transmute::<f16>(mk) }.ok_or_else(|| {
                        SynaptixError::Cuda("linear_quant MXFP8: transmute x→f16".into())
                    })?;
                    let mut x_fp8 = unsafe { stream.alloc::<u8>(mk) }.map_err(|e| {
                        SynaptixError::Cuda(format!("linear_quant MXFP8: alloc x_fp8: {e:?}"))
                    })?;
                    let mut x_sc = unsafe { stream.alloc::<u8>(mk / 32) }.map_err(|e| {
                        SynaptixError::Cuda(format!("linear_quant MXFP8: alloc x_sc: {e:?}"))
                    })?;
                    crate::elementwise::quant::mxfp8_quant_natural(
                        &qk, &stream, &x_view, &mut x_fp8, &mut x_sc, 1, k as u32,
                    )?;
                    let mut out_view =
                        unsafe { out_buf.slice_mut().transmute_mut::<f16>(mn) }.ok_or_else(|| {
                            SynaptixError::Cuda("linear_quant MXFP8: transmute out→f16".into())
                        })?;
                    crate::best_cu::gemv::gemv_mxfp8::gemv_mxfp8(
                        &gv,
                        &stream,
                        w_packed,
                        w_scales,
                        &x_fp8,
                        &x_sc,
                        &mut out_view,
                        nn as u32,
                        k as u32,
                    )?;
                } else {
                    // prefill: нативное MXFP8×MXFP8 v1-ядро (cp.async, порт gau-nernst sm120,
                    // cos=0.999999 на outlier, needle связно). Обоих операнда MXFP8 — быстрее
                    // dequant→BF16 (×1.3-1.95). Возвращает false, если форма не 128-кратная
                    // (N%128 / K%128) → тогда фолбэк dequant→BF16 ниже.
                    let handled = crate::gemm::dispatch::mxfp8_linear_tiled(
                        &qk,
                        &ctx,
                        &stream,
                        x_buf.slice(),
                        out_buf.slice_mut(),
                        w,
                        m,
                        bf16,
                    )?;
                    if !handled && bf16 {
                        return Err(SynaptixError::Unsupported(
                            "linear_quant MXFP8: BF16-активация вне tiled-формы",
                        ));
                    }
                    if !handled {
                        // Голова N (кратная 128) — тем же tiled-ядром, хвост —
                        // деквант полосами. Прежний путь дековантовал W целиком
                        // (N*K*2 = 2.5 ГиБ на lm_head 202048×6656) и на полной
                        // карте падал в OOM на каждом шаге спекуляции.
                        crate::gemm::dispatch::mxfp8_linear_dequant_fallback(
                            &qk,
                            &ctx,
                            &stream,
                            x_buf.slice(),
                            out_buf.slice_mut(),
                            w,
                            m,
                        )?;
                    }
                }
                Ok(())
            }
            _ => Err(SynaptixError::Unsupported("linear_quant: dtype веса")),
        }
    }

    fn quantize_nvfp4(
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
        let quant_k = crate::elementwise::quant::Nvfp4QuantKernels::for_context(&ctx)?;

        let nk = n * k;
        let w_view = unsafe { w_buf.slice().transmute::<f16>(nk) }
            .ok_or_else(|| SynaptixError::Cuda("quantize_nvfp4: transmute w→f16".into()))?;

        let packed_bytes = nk / 2;
        let scales_bytes = crate::elementwise::quant::nvfp4_scale_buffer_size(n, k);
        let mut packed = stream
            .alloc_zeros::<u8>(packed_bytes)
            .map_err(|e| SynaptixError::Cuda(format!("quantize_nvfp4: alloc packed: {e:?}")))?;
        let mut scales = stream
            .alloc_zeros::<u8>(scales_bytes)
            .map_err(|e| SynaptixError::Cuda(format!("quantize_nvfp4: alloc scales: {e:?}")))?;
        crate::elementwise::quant::quantize_f16_to_nvfp4_view(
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

    fn quantize_mxfp8(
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
        let quant_k = crate::elementwise::quant::Mxfp8QuantKernels::for_context(&ctx)?;

        let nk = n * k;
        let w_view = unsafe { w_buf.slice().transmute::<f16>(nk) }
            .ok_or_else(|| SynaptixError::Cuda("quantize_mxfp8: transmute w→f16".into()))?;

        let mut packed = stream
            .alloc_zeros::<u8>(nk)
            .map_err(|e| SynaptixError::Cuda(format!("quantize_mxfp8: alloc packed: {e:?}")))?;
        let mut scales = stream
            .alloc_zeros::<u8>(n * (k / 32))
            .map_err(|e| SynaptixError::Cuda(format!("quantize_mxfp8: alloc scales: {e:?}")))?;
        crate::elementwise::quant::mxfp8_quant_natural(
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

    fn quantize_sq(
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
            DType::F16 => crate::elementwise::sq_quant::SqQuantKernels::for_context(&ctx)?,
            DType::BF16 => crate::elementwise::sq_quant::SqQuantKernels::for_context_bf16(&ctx)?,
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
        crate::elementwise::sq_quant::sq_quant(&kernels, &stream, &src_v, &mut out_v, bits, n as u32, k as u32)?;
        Ok(Storage::Cuda(CudaBuf::new(ctx, stream, out, ord)))
    }

    fn nvfp4_gemv_a16(&self, device: synaptix_core::device::Device, w: u64, s: u64, x: u64, out: u64, n: usize, k: usize, m: usize) -> Result<()> {
        let synaptix_core::device::Device::Cuda(ord) = device else {
            return Err(SynaptixError::Unsupported("nvfp4_gemv_a16: не CUDA"));
        };
        let ctx = synaptix_core::device::cuda::get(ord)?;
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kern = crate::kernels::qwen4_decode::Qwen4DecodeKernels::for_context(&ctx)?;
        crate::kernels::qwen4_decode::nvfp4_gemv_a16(&kern, &stream, w, s, x, out, n as u32, k as u32, m as u32)
    }

    fn inkling2_launch(&self, device: synaptix_core::device::Device, kernel: &str, a: &synaptix_core::backend::Ink2Launch, grid: (u32, u32, u32), block: u32) -> Result<()> {
        let synaptix_core::device::Device::Cuda(ord) = device else {
            return Err(SynaptixError::Unsupported("inkling2_launch: не CUDA"));
        };
        let ctx = synaptix_core::device::cuda::get(ord)?;
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let k = crate::kernels::inkling2::Inkling2Kernels::for_context(&ctx)?;
        k.launch(&stream, kernel, a, grid, block)
    }

    fn hy4_launch(&self, device: synaptix_core::device::Device, kernel: &str, a: &synaptix_core::backend::Ink2Launch, grid: (u32, u32, u32), block: u32) -> Result<()> {
        let synaptix_core::device::Device::Cuda(ord) = device else {
            return Err(SynaptixError::Unsupported("hy4_launch: не CUDA"));
        };
        let ctx = synaptix_core::device::cuda::get(ord)?;
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let k = crate::kernels::hy4::Hy4Kernels::for_context(&ctx)?;
        k.launch(&stream, kernel, a, grid, block)
    }

    fn moe_shared_fused(&self, device: synaptix_core::device::Device, a: &synaptix_core::backend::SeLaunch) -> Result<()> {
        let synaptix_core::device::Device::Cuda(ord) = device else {
            return Err(SynaptixError::Unsupported("moe_shared_fused: не CUDA"));
        };
        let ctx = synaptix_core::device::cuda::get(ord)?;
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let k = crate::kernels::qwen4_decode::Qwen4DecodeKernels::for_context(&ctx)?;
        crate::kernels::qwen4_decode::se_fused(&k, &stream, a)
    }

    fn qwen4_hc_fused(&self, device: synaptix_core::device::Device, a: &synaptix_core::backend::HcLaunch) -> Result<()> {
        let synaptix_core::device::Device::Cuda(ord) = device else {
            return Err(SynaptixError::Unsupported("qwen4_hc_fused: не CUDA"));
        };
        let ctx = synaptix_core::device::cuda::get(ord)?;
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let k = crate::kernels::qwen4_decode::Qwen4DecodeKernels::for_context(&ctx)?;
        crate::kernels::qwen4_decode::hc_fused(&k, &stream, a)
    }

    fn moe_zc_lru(&self, device: synaptix_core::device::Device, a: &synaptix_core::backend::ZcLaunch) -> Result<()> {
        use cudarc::driver::PushKernelArg;
        #[repr(transparent)]
        struct Arg(synaptix_core::backend::ZcLaunch);
        unsafe impl cudarc::driver::DeviceRepr for Arg {}
        type Fns = (usize, Arc<cudarc::driver::CudaModule>, cudarc::driver::CudaFunction, cudarc::driver::CudaFunction, cudarc::driver::CudaFunction, cudarc::driver::CudaFunction, cudarc::driver::CudaFunction, cudarc::driver::CudaFunction);
        static CACHE: std::sync::OnceLock<parking_lot::Mutex<Vec<Fns>>> = std::sync::OnceLock::new();
        let synaptix_core::device::Device::Cuda(ord) = device else {
            return Err(SynaptixError::Unsupported("moe_zc_lru: не CUDA"));
        };
        let ctx = synaptix_core::device::cuda::get(ord)?;
        // `_pad & 1 != 0` — упреждающая подкачка: вся пачка идёт loader-стримом,
        // параллельно счёту в default (порядок — события у вызывающего).
        // `_pad & 2 != 0` — вход роутера BF16 (иначе F16).
        let prefetch = (a._pad & 1) != 0;
        let bf16 = (a._pad & 2) != 0;
        let stream = if prefetch {
            synaptix_core::device::cuda::loader_stream(ord)?
        } else {
            synaptix_core::device::cuda::default_stream(ord)?
        };
        let key = Arc::as_ptr(&ctx) as usize;
        let (lru, copy, router, router_bf16, topk, lru_w) = {
            let mut g = CACHE.get_or_init(|| parking_lot::Mutex::new(Vec::new())).lock();
            match g.iter().find(|f| f.0 == key) {
                Some(f) => (f.2.clone(), f.3.clone(), f.4.clone(), f.5.clone(), f.6.clone(), f.7.clone()),
                None => {
                    let m = crate::kernels::compile::compile_module(&ctx, include_str!("cu/fused/moe_zc_stage.cu"), "moe_zc_stage.cu")?;
                    let l = crate::kernels::compile::load_fn(&m, "zc_lru")?;
                    let c = crate::kernels::compile::load_fn(&m, "zc_copy")?;
                    let r = crate::kernels::compile::load_fn(&m, "zc_router")?;
                    let rb = crate::kernels::compile::load_fn(&m, "zc_router_bf16")?;
                    let t = crate::kernels::compile::load_fn(&m, "zc_topk")?;
                    let lw = crate::kernels::compile::load_fn(&m, "zc_lru_w")?;
                    g.push((key, m, l.clone(), c.clone(), r.clone(), rb.clone(), t.clone(), lw.clone()));
                    (l, c, r, rb, t, lw)
                }
            }
        };
        if (a.gu_bytes | a.dn_bytes | a.gu_s_bytes | a.dn_s_bytes) % 16 != 0 {
            return Err(SynaptixError::Unsupported("moe_zc_lru: размеры блобов не кратны 16"));
        }
        if (a.gu_s_bytes | a.dn_s_bytes) != 0 && (a.host_gu_s == 0 || a.host_dn_s == 0 || a.cp_src_gu_s == 0 || a.cp_src_dn_s == 0) {
            return Err(SynaptixError::Unsupported("moe_zc_lru: масштабы без адресов в RAM или скретча копии"));
        }
        let arg = Arg(*a);
        if a.router_w != 0 {
            if a.experts > 1024 || a.k == 0 || a.k > 64 || a.h % 4 != 0 || a.rows * a.k != a.pairs {
                return Err(SynaptixError::Unsupported("moe_zc_lru: форма роутера"));
            }
            let mut b = stream.launch_builder(if bf16 { &router_bf16 } else { &router });
            b.arg(&arg);
            unsafe { b.launch(cudarc::driver::LaunchConfig { grid_dim: (a.experts.div_ceil(8), a.rows, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }
                .map_err(|e| SynaptixError::Cuda(format!("launch zc_router: {e:?}")))?;
            let mut b = stream.launch_builder(&topk);
            b.arg(&arg);
            unsafe { b.launch(cudarc::driver::LaunchConfig { grid_dim: (a.rows, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }
                .map_err(|e| SynaptixError::Cuda(format!("launch zc_topk: {e:?}")))?;
        }
        // Шаг декода (до 32 пар) — варп-версия; `SYN_ZC_LRU_SERIAL=1` — прежняя.
        static FORCE_SERIAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let serial = prefetch || a.pairs > 32 || *FORCE_SERIAL.get_or_init(|| std::env::var("SYN_ZC_LRU_SERIAL").is_ok());
        let mut b = stream.launch_builder(if serial { &lru } else { &lru_w });
        b.arg(&arg);
        unsafe { b.launch(cudarc::driver::LaunchConfig { grid_dim: (1, 1, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 }) }
            .map_err(|e| SynaptixError::Cuda(format!("launch zc_lru: {e:?}")))?;
        let mut b = stream.launch_builder(&copy);
        b.arg(&arg);
        unsafe { b.launch(cudarc::driver::LaunchConfig { grid_dim: (a.pairs, 16, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }
            .map_err(|e| SynaptixError::Cuda(format!("launch zc_copy: {e:?}")))?;
        Ok(())
    }

    fn quantize_ggml(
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
            DType::F16 => crate::elementwise::iq3s128_quant::Iq3s128QuantKernels::for_context(&ctx)?,
            DType::BF16 => crate::elementwise::iq3s128_quant::Iq3s128QuantKernels::for_context_bf16(&ctx)?,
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
        crate::elementwise::iq3s128_quant::iq3s128_quant(&kernels, &stream, &src_v, imp_dev.as_ref(), &mut out_v, n as u32, k as u32)?;
        Ok(Storage::Cuda(CudaBuf::new(ctx, stream, out, ord)))
    }

    fn nvfp4_encode_rows(&self, w: (&Storage, &Layout), a: &synaptix_core::backend::Nvfp4EncodeArgs<'_>, _stream: &Stream) -> Result<(Vec<u8>, Vec<u8>, Storage)> {
        let (w_st, w_lo) = w;
        if !w_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        if w_lo.dtype() != DType::F32 {
            return Err(SynaptixError::Unsupported("nvfp4_encode_rows: вход только F32"));
        }
        let (ctx, stream) = ctx_stream_of(w_st, "nvfp4_encode_rows")?;
        let ord = w_st.as_cuda().map(|b| b.ordinal()).unwrap_or(0);
        let kernels = crate::elementwise::nvfp4_encode::Nvfp4EncodeKernels::for_context(&ctx, &stream)?;
        let src = w_st.as_cuda().ok_or(SynaptixError::Unsupported("nvfp4_encode_rows: w не на карте"))?.slice();
        let off = w_lo.byte_offset();
        let bytes = src.slice(off..off + a.n * a.width * 4);
        // SAFETY: f32-вид на те же байты (выравнивание буфера карты ≥ 256).
        let view = unsafe { bytes.transmute::<f32>(a.n * a.width) }.ok_or(SynaptixError::Unsupported("nvfp4_encode_rows: вид f32"))?;
        let (p, s, deq) = crate::elementwise::nvfp4_encode::nvfp4_encode_rows(&kernels, &stream, &view, a)?;
        Ok((p, s, Storage::Cuda(CudaBuf::new(ctx, stream, deq, ord))))
    }

    fn nvfp4_dequant(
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
            DType::F16 => crate::elementwise::blockq::BlockqDequantKernels::for_context(&ctx)?,
            DType::BF16 => crate::elementwise::blockq::BlockqDequantKernels::for_context_bf16(&ctx)?,
            _ => return Err(SynaptixError::Unsupported("nvfp4_dequant: выход только F16/BF16")),
        };
        let p = packed.as_cuda().ok_or(SynaptixError::Unsupported("nvfp4_dequant: packed не на карте"))?.slice();
        let s = scales.as_cuda().ok_or(SynaptixError::Unsupported("nvfp4_dequant: scales не на карте"))?.slice();
        let dst = out_st.as_cuda_mut().ok_or(SynaptixError::Unsupported("nvfp4_dequant: out не на карте"))?.slice_mut();
        let mut dst_v = dst.as_view_mut();
        crate::elementwise::blockq::blockq_dequant_band_syn(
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

    fn linear(
        &self,
        x: (&Storage, &Layout),
        w: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        let (x_st, x_lo) = x;
        let (w_st, w_lo) = w;
        let (out_st, _out_lo) = out;
        let dtype = x_lo.dtype();
        if w_lo.dtype() != dtype {
            return Err(SynaptixError::Unsupported(
                "cuda linear: dtype mismatch x/w",
            ));
        }
        // x: [.., K] → M = numel/K; w: [N, K]; out: [.., N].
        let k = *x_lo
            .dims()
            .last()
            .ok_or(SynaptixError::Unsupported("cuda linear: x scalar"))?;
        let m = x_lo.numel() / k.max(1);
        if w_lo.dims().len() != 2 || w_lo.dims()[1] != k {
            return Err(SynaptixError::Unsupported("cuda linear: weight shape"));
        }
        if !x_lo.is_contiguous() || !w_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let n = w_lo.dims()[0];

        let x_buf = x_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda linear: x non-cuda"))?;
        let w_buf = w_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda linear: w non-cuda"))?;
        let out_buf = out_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda linear: out non-cuda"))?;
        let ctx = x_buf.device().clone();
        let ord = x_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;

        // Декод (M=1) и горстка строк (спекулятивная пара MTP и т. п., M ≤ 4) →
        // GEMV по строкам: GEMM на M=2 шёл одним блоком (gemm_f32_nn роутера
        // 116 мкс против 10 у GEMV). `SYN_LINEAR_GEMV_ROWS` — порог M.
        if m == 1 || m <= small_m_gemv_rows() {
            let kernels = crate::best_cu::gemv::mma_gemv::MmaGemvKernels::for_context(&ctx)?;
            let es = dtype.bytes_for_numel(1);
            for r in 0..m {
                crate::best_cu::gemv::mma_gemv::gemv_linear_u8(
                    &kernels,
                    &stream,
                    w_buf.slice(),
                    w_lo.byte_offset(),
                    x_buf.slice(),
                    x_lo.byte_offset() + r * k * es,
                    out_buf.slice_mut(),
                    r * n * es,
                    n as u32,
                    k as u32,
                    dtype,
                )?;
            }
            return Ok(());
        }

        // Prefill (M>1) → CUTLASS Linear GEMM (ColumnMajor-B, без транспонирования
        // веса). device_ptr берёт базу буфера → требуем offset 0 (иначе fallback).
        if x_lo.offset() != 0 || w_lo.offset() != 0 {
            return Err(SynaptixError::Unsupported(
                "cuda linear M>1: nonzero offset → matmul path",
            ));
        }
        // best_cu TN GEMM (свой NVRTC, cutlass-рецепт, float-acc, bit-exact). Y=X@Wᵀ
        // совпадает по layout. Покрывает ЛЮБЫЕ M/N/K: part-ядро (bounds-checked M/N) +
        // K-tail zero-pad. Один gemm_bf16_impl<T> → BF16 и F16 (entry per-dtype).
        if dtype == DType::BF16 || dtype == DType::F16 {
            let bk = crate::best_cu::gemm::gemm_bf16::BestGemmBf16Kernels::for_context(&ctx)?;
            let (w_s, x_s, out_s) = (w_buf.slice(), x_buf.slice(), out_buf.slice_mut());
            return if dtype == DType::BF16 {
                crate::best_cu::gemm::gemm_bf16::best_gemm_bf16_linear_u8(
                    &bk, &stream, w_s, x_s, out_s, n as u32, k as u32, m as u32, None, None,
                )
            } else {
                crate::best_cu::gemm::gemm_bf16::best_gemm_f16tn_linear_u8(
                    &bk, &stream, w_s, x_s, out_s, n as u32, k as u32, m as u32, None, None,
                )
            };
        }
        // best_cu покрыл BF16/F16 TN выше. Остаток (F32) →
        // Unsupported → run_linear падает в matmul-fallback (transpose + NN).
        Err(SynaptixError::Unsupported(
            "cuda linear M>1: не BF16/F16 best_cu (F32 → matmul-fallback)",
        ))
    }

    fn linear_epilogue(
        &self,
        x: (&Storage, &Layout),
        w: (&Storage, &Layout),
        bias: Option<(&Storage, &Layout)>,
        residual: Option<(&Storage, &Layout)>,
        out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        let (x_st, x_lo) = x;
        let (w_st, w_lo) = w;
        let (out_st, _out_lo) = out;
        let dtype = x_lo.dtype();
        if !matches!(dtype, DType::BF16 | DType::F16) || w_lo.dtype() != dtype {
            return Err(SynaptixError::Unsupported("linear_epilogue: dtype"));
        }
        let k = *x_lo
            .dims()
            .last()
            .ok_or(SynaptixError::Unsupported("linear_epilogue: x scalar"))?;
        let m = x_lo.numel() / k.max(1);
        // Горстка строк без bias/residual — путём `linear` (GEMV по строкам).
        let few = m <= small_m_gemv_rows() && bias.is_none() && residual.is_none();
        if m <= 1 || few || w_lo.dims().len() != 2 || w_lo.dims()[1] != k {
            return Err(SynaptixError::Unsupported("linear_epilogue: shape/M"));
        }
        if !x_lo.is_contiguous() || !w_lo.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        if x_lo.offset() != 0 || w_lo.offset() != 0 {
            return Err(SynaptixError::Unsupported("linear_epilogue: nonzero offset"));
        }
        let n = w_lo.dims()[0];
        let bias_v = match bias {
            Some((b_st, b_lo)) => {
                if b_lo.dtype() != dtype || !b_lo.is_contiguous() || b_lo.numel() != n {
                    return Err(SynaptixError::Unsupported("linear_epilogue: bias shape"));
                }
                Some(
                    b_st.as_cuda()
                        .ok_or(SynaptixError::Unsupported("linear_epilogue: bias non-cuda"))?,
                )
            }
            None => None,
        };
        let res_v = match residual {
            Some((r_st, r_lo)) => {
                if r_lo.dtype() != dtype || !r_lo.is_contiguous() || r_lo.numel() != m * n
                    || r_lo.offset() != 0
                {
                    return Err(SynaptixError::Unsupported("linear_epilogue: residual shape"));
                }
                Some(
                    r_st.as_cuda()
                        .ok_or(SynaptixError::Unsupported("linear_epilogue: residual non-cuda"))?,
                )
            }
            None => None,
        };
        let x_buf = x_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("linear_epilogue: x non-cuda"))?;
        let w_buf = w_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("linear_epilogue: w non-cuda"))?;
        let out_buf = out_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("linear_epilogue: out non-cuda"))?;
        let ctx = x_buf.device().clone();
        let ord = x_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let bk = crate::best_cu::gemm::gemm_bf16::BestGemmBf16Kernels::for_context(&ctx)?;
        let (w_s, x_s, out_s) = (w_buf.slice(), x_buf.slice(), out_buf.slice_mut());
        let b_s = bias_v.map(|b| b.slice());
        let r_s = res_v.map(|r| r.slice());
        if dtype == DType::BF16 {
            crate::best_cu::gemm::gemm_bf16::best_gemm_bf16_linear_u8(
                &bk, &stream, w_s, x_s, out_s, n as u32, k as u32, m as u32, b_s, r_s,
            )
        } else {
            crate::best_cu::gemm::gemm_bf16::best_gemm_f16tn_linear_u8(
                &bk, &stream, w_s, x_s, out_s, n as u32, k as u32, m as u32, b_s, r_s,
            )
        }
    }

    fn train_op(
        &self,
        op: synaptix_core::backend::train::TrainOp,
        inputs: &[(&Storage, &Layout)],
        outputs: &mut [(&mut Storage, &Layout)],
        _stream: &Stream,
    ) -> Result<()> {
        crate::train::run_train_op(op, inputs, outputs)
    }

    fn silu_and_mul(
        &self,
        gate: (&Storage, &Layout),
        up: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        use crate::fused::silu_and_mul::{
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

    fn nvfp4_quantize_act(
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
            DType::F16 => crate::elementwise::quant::Nvfp4QuantKernels::for_context(&ctx)?,
            DType::BF16 => crate::elementwise::quant::Nvfp4QuantKernels::for_context_bf16(&ctx)?,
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
        crate::gemm::dispatch::nvfp4_quantize_act(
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

    fn silu_mul_quant_nvfp4(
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

    fn gelu_tanh_mul_quant_nvfp4(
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

    fn rms_mod_quant_nvfp4(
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
            0 => crate::fused::rms_mod_quant::NormQuantKind::RmsMod,
            1 => crate::fused::rms_mod_quant::NormQuantKind::LnMod,
            2 => crate::fused::rms_mod_quant::NormQuantKind::RmsW { qwen: false },
            3 => crate::fused::rms_mod_quant::NormQuantKind::RmsW { qwen: true },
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
        let kernels = crate::fused::rms_mod_quant::RmsModQuantKernels::for_context(&ctx)?;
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
        crate::fused::rms_mod_quant::run_rms_mod_quant_u8(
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

    fn rms_segmod_quant(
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
        let kernels = crate::fused::rms_mod_quant::RmsModQuantKernels::for_context(&ctx)?;
        let (s_buf, b_buf, r_buf) = (buf(scale.0)?, buf(shift.0)?, buf(ridx.0)?);
        let p_buf = packed_out.as_cuda_mut().ok_or(SynaptixError::Unsupported("rms_segmod_quant: packed non-cuda"))?;
        let p_sl = p_buf.slice_mut();
        let sc_buf = scales_out.as_cuda_mut().ok_or(SynaptixError::Unsupported("rms_segmod_quant: scales non-cuda"))?;
        crate::fused::rms_mod_quant::run_rms_segmod_quant_u8(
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

    fn gate_residual_seg(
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
        let k = crate::fused::seg_mod::SegModKernels::for_context(&ctx)?;
        let (y_buf, g_buf, r_buf) = (buf(y.0)?, buf(g.0)?, buf(ridx.0)?);
        let o_buf = out.as_cuda_mut().ok_or(SynaptixError::Unsupported("gate_residual_seg: out non-cuda"))?;
        crate::fused::seg_mod::gate_residual_seg(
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

    fn silu_mul_quant_mxfp8(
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
        let k = crate::fused::seg_mod::SegModKernels::for_context(&ctx)?;
        let p = packed_out.as_cuda_mut().ok_or(SynaptixError::Unsupported("silu_mul_quant_mxfp8: packed non-cuda"))?;
        let p_sl = p.slice_mut();
        let s = scales_out.as_cuda_mut().ok_or(SynaptixError::Unsupported("silu_mul_quant_mxfp8: scales non-cuda"))?;
        crate::fused::seg_mod::silu_mul_quant_mxfp8(&k, &stream, (x_buf.slice(), x.1.byte_offset()), p_sl, s.slice_mut(), m, f, x.1.dtype())
    }

    fn nvfp4_prescale_quant(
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
            DType::BF16 => crate::elementwise::quant::Nvfp4QuantKernels::for_context_bf16(&ctx)?,
            DType::F16 => crate::elementwise::quant::Nvfp4QuantKernels::for_context(&ctx)?,
            _ => return Err(SynaptixError::Unsupported("nvfp4_prescale_quant: dtype")),
        };
        let n = m * k;
        let off = x.1.byte_offset();
        let xv = unsafe { x_buf.slice().slice(off..off + n * 2).transmute::<half::f16>(n) }
            .ok_or_else(|| SynaptixError::Cuda("nvfp4_prescale_quant: transmute".into()))?;
        let mut inv: cudarc::driver::CudaSlice<u8> = stream.alloc_zeros(2).map_err(|e| SynaptixError::Cuda(format!("{e:?}")))?;
        let p = packed_out.as_cuda_mut().ok_or(SynaptixError::Unsupported("nvfp4_prescale_quant: packed"))?;
        let p_sl = p.slice_mut();
        let sc = scales_out.as_cuda_mut().ok_or(SynaptixError::Unsupported("nvfp4_prescale_quant: scales"))?;
        let sc_sl = sc.slice_mut();
        let so = scale_out.as_cuda_mut().ok_or(SynaptixError::Unsupported("nvfp4_prescale_quant: scale"))?;
        crate::elementwise::quant::nvfp4_prescale_quant(&qk, &stream, &xv, p_sl, sc_sl, &mut inv, so.slice_mut(), m as u32, k as u32, target)
    }

    fn layer_norm_plain(&self, x: (&Storage, &Layout), out: &mut Storage, rows: usize, n: usize, eps: f32, _stream: &Stream) -> Result<()> {
        if !x.1.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let x_buf = x.0.as_cuda().ok_or(SynaptixError::Unsupported("layer_norm_plain: non-cuda"))?;
        let ord = x_buf.ordinal();
        let ctx = synaptix_core::device::cuda::get(ord)?;
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let k = crate::fused::seg_mod::SegModKernels::for_context(&ctx)?;
        let o = out.as_cuda_mut().ok_or(SynaptixError::Unsupported("layer_norm_plain: out"))?;
        crate::fused::seg_mod::layer_norm_plain(&k, &stream, (x_buf.slice(), x.1.byte_offset()), o.slice_mut(), rows, n, eps, x.1.dtype())
    }

    fn qk_norm_rope(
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
        let k = crate::fused::seg_mod::SegModKernels::for_context(&ctx)?;
        let (w_buf, c_buf, s_buf) = (buf(w.0)?, buf(cos.0)?, buf(sin.0)?);
        let o_buf = out.as_cuda_mut().ok_or(SynaptixError::Unsupported("qk_norm_rope: out non-cuda"))?;
        crate::fused::seg_mod::qk_norm_rope(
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

    fn rms_mod_quant_mxfp8(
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
            0 => crate::fused::rms_mod_quant::NormQuantKind::RmsMod,
            1 => crate::fused::rms_mod_quant::NormQuantKind::LnMod,
            2 => crate::fused::rms_mod_quant::NormQuantKind::RmsW { qwen: false },
            3 => crate::fused::rms_mod_quant::NormQuantKind::RmsW { qwen: true },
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
        let kernels = crate::fused::rms_mod_quant::RmsModQuantKernels::for_context(&ctx)?;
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
        crate::fused::rms_mod_quant::run_rms_mod_quant_u8(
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

    fn mxfp8_quantize_act(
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
        // Вьюха типизирована f16 ради размера элемента; BF16-модуль читает те
        // же байты как bf16.
        let qk = if bf16 {
            crate::elementwise::quant::Mxfp8QuantKernels::for_context_bf16(&ctx)?
        } else {
            crate::elementwise::quant::Mxfp8QuantKernels::for_context(&ctx)?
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
        crate::elementwise::quant::mxfp8_quant_natural(
            &qk,
            &stream,
            &x_view,
            p_buf.slice_mut(),
            s_buf.slice_mut(),
            m as u32,
            k as u32,
        )
    }

    fn linear_quant_prequant(
        &self,
        packed_x: &Storage,
        scales_x: &Storage,
        w: &QuantWeight,
        out: (&mut Storage, &Layout),
        m: usize,
        _stream: &Stream,
    ) -> Result<()> {
        let p_buf = packed_x
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("linear_quant_prequant: packed non-cuda"))?;
        let s_buf = scales_x
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("linear_quant_prequant: scales non-cuda"))?;
        let ord = p_buf.ordinal();
        let ctx = synaptix_core::device::cuda::get(ord)?;
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let out_buf = out
            .0
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("linear_quant_prequant: out non-cuda"))?;
        let out_bf16 = out.1.dtype() == DType::BF16;
        match w.dtype() {
            DType::NVFP4 => {
                let (gemm_k, gemv_k, quant_k) = if out_bf16 {
                    (
                        crate::best_cu::gemm::gemm_nvfp4::Nvfp4MmaGemmShufKernels::for_context_bf16(&ctx)?,
                        crate::best_cu::gemv::gemv_nvfp4::Nvfp4MmaGemvShufKernels::for_context_bf16(&ctx)?,
                        crate::elementwise::quant::Nvfp4QuantKernels::for_context_bf16(&ctx)?,
                    )
                } else {
                    (
                        crate::best_cu::gemm::gemm_nvfp4::Nvfp4MmaGemmShufKernels::for_context(&ctx)?,
                        crate::best_cu::gemv::gemv_nvfp4::Nvfp4MmaGemvShufKernels::for_context(&ctx)?,
                        crate::elementwise::quant::Nvfp4QuantKernels::for_context(&ctx)?,
                    )
                };
                crate::gemm::dispatch::nvfp4_linear_f16(
                    &gemm_k,
                    &gemv_k,
                    &quant_k,
                    &ctx,
                    &stream,
                    ord,
                    p_buf.slice(), // x_u8 не используется при prequant=Some
                    out_buf.slice_mut(),
                    w,
                    m as u32,
                    out_bf16,
                    Some((p_buf.slice(), s_buf.slice())),
                )?;
                Ok(())
            }
            // Декод: активация уже квантована (natural [K] + [K/32]) — прямой
            // GEMV, выход в F16 или BF16 по dtype `out`.
            DType::MXFP8 if m == 1 => {
                let k = w.k();
                let nn = w.n();
                let gv = if out_bf16 {
                    crate::best_cu::gemv::gemv_mxfp8::GemvMxfp8Kernels::for_context_bf16(&ctx)?
                } else {
                    crate::best_cu::gemv::gemv_mxfp8::GemvMxfp8Kernels::for_context(&ctx)?
                };
                let w_packed_arc = w.packed_arc().ok_or_else(|| {
                    SynaptixError::Cuda("linear_quant_prequant MXFP8: packed W освобождён".into())
                })?;
                let w_packed = w_packed_arc
                    .as_cuda()
                    .ok_or(SynaptixError::Unsupported("linear_quant_prequant MXFP8: packed W non-cuda"))?
                    .slice();
                let w_scales = w
                    .scales()
                    .as_cuda()
                    .ok_or(SynaptixError::Unsupported("linear_quant_prequant MXFP8: scales W non-cuda"))?
                    .slice();
                if p_buf.slice().len() < k || s_buf.slice().len() < k / 32 {
                    return Err(SynaptixError::Unsupported(
                        "linear_quant_prequant MXFP8: пара активации короче K",
                    ));
                }
                let mut out_view =
                    unsafe { out_buf.slice_mut().transmute_mut::<half::f16>(nn) }.ok_or_else(|| {
                        SynaptixError::Cuda("linear_quant_prequant MXFP8: transmute out".into())
                    })?;
                crate::best_cu::gemv::gemv_mxfp8::gemv_mxfp8(
                    &gv,
                    &stream,
                    w_packed,
                    w_scales,
                    p_buf.slice(),
                    s_buf.slice(),
                    &mut out_view,
                    nn as u32,
                    k as u32,
                )
            }
            DType::MXFP8 => crate::gemm::dispatch::mxfp8_linear_prequant(
                &ctx,
                &stream,
                p_buf.slice(),
                s_buf.slice(),
                out_buf.slice_mut(),
                w,
                m as u32,
                out_bf16,
            ),
            _ => Err(SynaptixError::Unsupported("linear_quant_prequant: вес не NVFP4/MXFP8")),
        }
    }

    fn rms_norm(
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
        let kernels = crate::reduction::rmsnorm::RmsNormKernels::for_context(&ctx)?;
        let variant = if qwen_gain {
            crate::reduction::rmsnorm::RmsVariant::Qwen
        } else {
            crate::reduction::rmsnorm::RmsVariant::Plain
        };
        crate::reduction::rmsnorm::run_rms_norm_u8(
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

    fn rms_norm_residual(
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
        let kernels = crate::fused::rmsnorm_residual::RmsNormResidualKernels::for_context(&ctx)?;
        let variant = if qwen_gain {
            crate::reduction::rmsnorm::RmsVariant::Qwen
        } else {
            crate::reduction::rmsnorm::RmsVariant::Plain
        };
        let h_buf = h_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda rms_norm_residual: hidden_out non-cuda"))?;
        let h_slice = h_buf.slice_mut();
        // SAFETY: hidden_out и y — разные тензоры (отдельные аллокации).
        let y_buf = y_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda rms_norm_residual: y non-cuda"))?;
        crate::fused::rmsnorm_residual::run_split_u8(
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

    fn layer_norm(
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
        let kernels = crate::reduction::layernorm::LayerNormKernels::for_context(&ctx)?;
        crate::reduction::layernorm::run_u8(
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

    fn rope_split(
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
        let kernels = crate::elementwise::rope::RopeKernels::for_context(&ctx)?;
        crate::elementwise::rope::run_rope_split_u8(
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

    fn rope_split_partial(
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
        let kernels = crate::elementwise::rope::RopeKernels::for_context(&ctx)?;
        crate::elementwise::rope::run_rope_split_partial_u8(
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

    fn rope_interleaved(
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
        // x: [B,S,H,D]; cos/sin: ПОЛНАЯ таблица [S,D] (любой layout с numel=S*D).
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
        let kernels = crate::elementwise::rope::RopeKernels::for_context(&ctx)?;
        crate::elementwise::rope::run_rope_interleaved_u8(
            &kernels, &stream,
            x_buf.slice(), x_lo.byte_offset(),
            out_buf.slice_mut(), 0,
            cos_buf.slice(), cos_lo.byte_offset(),
            sin_buf.slice(), sin_lo.byte_offset(),
            rows as u32, h as u32, s_len as u32, d as u32, dtype,
        )
    }

    fn flash_attention(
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
        // K/V: contiguous ИЛИ strided view preallocated буфера [B,nkv,max_seq,hd].
        // Выводим physical t_stride (число элементов на один T-row) = stride[1]/hd.
        // Требуем row-major инкремент по (T,hd): stride[3]==1, stride[2]==hd,
        // регулярный per-batch шаг stride[0]==nkv*stride[1]. Активная длина = t_kv.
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

        // FP8 (BHSD = BSHD с B'=B·H, H'=1): плотные K/V без смещений.
        if t_stride as usize == t_kv
            && q_lo.offset() == 0
            && k_lo.offset() == 0
            && v_lo.offset() == 0
            && fp8_attention_applies(dtype, d, causal, nh, nkv, t_q, t_kv)
        {
            let k8 = crate::attention::flash_fp8::FlashFp8Kernels::for_dtype(&ctx, dtype)?;
            return crate::attention::flash_fp8::flash_fp8_bshd(
                &k8, &stream, (q_buf.slice(), 0), (k_buf.slice(), 0), (v_buf.slice(), 0), out_buf.slice_mut(), b * nh, 1, t_q, t_kv, scale, true,
            );
        }

        // Выбор attention-backend.
        // Prefill (Tq>1) → flash_splitq (FA-2-схема: split-Q BM=64, softmax в
        // регистрах, mma.sync m16n8k16), hd∈{64,128,256}, F16/BF16.
        // Decode (Tq=1) → flash-decode (split-K по KV; Q-тайл prefill-ядра
        // тратил бы 63/64 строк). SYN_ATTN=fa2 — скалярный FA-2 (диагностика).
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
            // FA-5 (split-Q, softmax в регистрах, FA-2-схема) — единственное
            // tensor-core prefill-ядро (flash_v4 удалён: серийный softmax был
            // полуфабрикатом). Tq любой (BM=64-тайл с ceil-гридом).
            let kernels = crate::attention::flash_splitq::FlashSplitQKernels::for_context(&ctx)?;
            return crate::attention::flash_splitq::flash_splitq_u8(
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
            let kernels = crate::attention::flash_bf16::FlashAttnBf16Kernels::for_context(&ctx)?;
            let n_rep = (nh / nkv) as u32;
            let q_pos_base = (t_kv - t_q) as u32;
            // combined dispatcher: single-row при Tq=1, tiled(m64) при Tq>1.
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
            // split_k: на decode (Tq=1) — max(occupancy, длина-KV). Для длинного KV
            // больше сегментов (до SPLIT_K_MAX=32) → параллельный скан. Prefill: 1.
            let rows = (b * nh * t_q) as u32;
            let split_k = if t_q == 1 {
                let occ = (128 / rows.max(1)).max(1);
                let long = (t_kv as u32).div_ceil(2048);
                occ.max(long).clamp(1, 32)
            } else {
                1
            };
            let kernels = crate::attention::flash_decode::FlashDecodeKernels::for_context(&ctx)?;
            crate::attention::flash_decode::flash_decode_u8(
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

    #[allow(clippy::too_many_arguments)]
    fn group_rms(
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
        let k = crate::kernels::qwen4_decode::Qwen4DecodeKernels::for_context(&ctx)?;
        let (xo, wo, oo) = (x.1.byte_offset(), w.1.byte_offset(), out.1.byte_offset());
        let ob = out.0.as_cuda_mut().ok_or(SynaptixError::Unsupported("group_rms: out non-cuda"))?;
        crate::kernels::qwen4_decode::group_rms_f16(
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

    fn hc_mix(
        &self,
        up: (&Storage, &Layout),
        normed: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        rows: usize,
        hc: usize,
        h: usize,
        _stream: &Stream,
    ) -> Result<()> {
        for lo in [up.1, normed.1, out.1] {
            if lo.dtype() != DType::F16 || !lo.strides().is_contiguous(lo.shape()) {
                return Err(SynaptixError::Unsupported("hc_mix: только contiguous F16"));
            }
        }
        let ub = up.0.as_cuda().ok_or(SynaptixError::Unsupported("hc_mix: non-cuda"))?;
        let nb = normed.0.as_cuda().ok_or(SynaptixError::Unsupported("hc_mix: non-cuda"))?;
        let ctx = ub.device().clone();
        let stream = synaptix_core::device::cuda::default_stream(ub.ordinal())?;
        let k = crate::kernels::qwen4_decode::Qwen4DecodeKernels::for_context(&ctx)?;
        let (uo, no, oo) = (up.1.byte_offset(), normed.1.byte_offset(), out.1.byte_offset());
        let ob = out.0.as_cuda_mut().ok_or(SynaptixError::Unsupported("hc_mix: out non-cuda"))?;
        crate::kernels::qwen4_decode::hc_mix_f16(
            &k,
            &stream,
            (ub.slice(), uo),
            (nb.slice(), no),
            (ob.slice_mut(), oo),
            rows as u32,
            hc as u32,
            h as u32,
        )
    }

    fn hc_inject(
        &self,
        hyper: (&Storage, &Layout),
        block: (&Storage, &Layout),
        w: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        rows: usize,
        hc: usize,
        h: usize,
        _stream: &Stream,
    ) -> Result<()> {
        for lo in [hyper.1, block.1, w.1, out.1] {
            if lo.dtype() != DType::F16 || !lo.strides().is_contiguous(lo.shape()) {
                return Err(SynaptixError::Unsupported("hc_inject: только contiguous F16"));
            }
        }
        let hb = hyper.0.as_cuda().ok_or(SynaptixError::Unsupported("hc_inject: non-cuda"))?;
        let bb = block.0.as_cuda().ok_or(SynaptixError::Unsupported("hc_inject: non-cuda"))?;
        let wb = w.0.as_cuda().ok_or(SynaptixError::Unsupported("hc_inject: non-cuda"))?;
        let ctx = hb.device().clone();
        let stream = synaptix_core::device::cuda::default_stream(hb.ordinal())?;
        let k = crate::kernels::qwen4_decode::Qwen4DecodeKernels::for_context(&ctx)?;
        let (ho, bo, wo, oo) =
            (hyper.1.byte_offset(), block.1.byte_offset(), w.1.byte_offset(), out.1.byte_offset());
        let ob = out.0.as_cuda_mut().ok_or(SynaptixError::Unsupported("hc_inject: out non-cuda"))?;
        crate::kernels::qwen4_decode::hc_inject_f16(
            &k,
            &stream,
            (hb.slice(), ho),
            (bb.slice(), bo),
            (wb.slice(), wo),
            (ob.slice_mut(), oo),
            rows as u32,
            hc as u32,
            h as u32,
        )
    }

    fn scale_act(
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
        let k = crate::kernels::qwen4_decode::Qwen4DecodeKernels::for_context(&ctx)?;
        let (xo, oo) = (x.1.byte_offset(), out.1.byte_offset());
        let ob = out.0.as_cuda_mut().ok_or(SynaptixError::Unsupported("scale_act: out non-cuda"))?;
        crate::kernels::qwen4_decode::scale_act_f16(
            &k,
            &stream,
            (xb.slice(), xo),
            (ob.slice_mut(), oo),
            n as u32,
            scale,
            act,
        )
    }

    fn weighted_rows_sum(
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
        let k = crate::kernels::qwen4_decode::Qwen4DecodeKernels::for_context(&ctx)?;
        let (po, wo, oo) = (parts.1.byte_offset(), w.1.byte_offset(), out.1.byte_offset());
        let ob = out
            .0
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("weighted_rows_sum: out non-cuda"))?;
        crate::kernels::qwen4_decode::weighted_rows_sum_f16(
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

    fn topk_rows(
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
        if cols > crate::kernels::topk_rows::MAX_COLS {
            return Err(SynaptixError::Unsupported("topk_rows: строка шире потолка"));
        }
        let src_buf = src_st.as_cuda().ok_or(SynaptixError::Unsupported("topk_rows: non-cuda"))?;
        let ctx = src_buf.device().clone();
        let ord = src_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::kernels::topk_rows::TopkRowsKernels::for_context(&ctx)?;
        // Срез клонировать нельзя — cudarc копирует данные, и ядро писало бы
        // в копию, оставив выход неинициализированным.
        let idx_buf = idx_st.as_cuda_mut().ok_or(SynaptixError::Unsupported("topk_rows: idx non-cuda"))?;
        let idx_slice = idx_buf.slice_mut();
        let val_buf = val_st.as_cuda_mut().ok_or(SynaptixError::Unsupported("topk_rows: val non-cuda"))?;
        crate::kernels::topk_rows::topk_rows_f32(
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

    fn topk_wide(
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
        let kernels = crate::kernels::topk_wide::TopkWideKernels::for_context(&ctx)?;
        let out_buf = out_st.as_cuda_mut().ok_or(SynaptixError::Unsupported("topk_wide: out non-cuda"))?;
        crate::kernels::topk_wide::topk_wide_f32(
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

    fn flash_attention_blocks(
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
        let kernels = crate::attention::flash_blocks::FlashBlocksKernels::for_context(&ctx)?;
        crate::attention::flash_blocks::flash_blocks_u8(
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
    fn flash_attention_blocks_mxfp8(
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
        let kernels = crate::attention::flash_blocks::FlashBlocksKernels::for_context(&ctx)?;
        crate::attention::flash_blocks::flash_blocks_mxfp8_u8(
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

    fn mxfp8_dequant(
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
        let kernels = crate::elementwise::quant::Mxfp8QuantKernels::for_context(&ctx)?;
        let p_off = p_lo.byte_offset();
        let s_off = s_lo.byte_offset();
        let p_view = p_buf.slice().slice(p_off..p_off + numel);
        let s_view = s_buf.slice().slice(s_off..s_off + rows * (k / 32));
        let o_buf = o_st.as_cuda_mut().ok_or(SynaptixError::Unsupported("mxfp8_dequant: out non-cuda"))?;
        let mut o_view = unsafe { o_buf.slice_mut().transmute_mut::<half::f16>(numel) }
            .ok_or_else(|| SynaptixError::Cuda("mxfp8_dequant: transmute выхода".into()))?;
        crate::elementwise::quant::mxfp8_dequant_to(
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


    fn block_dequant(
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
            DType::F16 => crate::elementwise::blockq::BlockqDequantKernels::for_context(&ctx)?,
            DType::BF16 => crate::elementwise::blockq::BlockqDequantKernels::for_context_bf16(&ctx)?,
            _ => return Err(SynaptixError::Unsupported("block_dequant: выход только F16/BF16")),
        };
        let dst = out_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("block_dequant: out не на карте"))?
            .slice_mut();
        crate::elementwise::blockq::blockq_dequant(&kernels, &stream, dtype, src, dst, n as u32, k as u32)
    }

    fn block_gather_dequant(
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
            DType::F16 => crate::elementwise::blockq::BlockqDequantKernels::for_context(&ctx)?,
            DType::BF16 => crate::elementwise::blockq::BlockqDequantKernels::for_context_bf16(&ctx)?,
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
        crate::elementwise::blockq::blockq_gather_dequant(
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

    fn quant_gemv_batched(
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
            crate::elementwise::blockq::BlockqGemvKernels::for_context_bf16(&ctx)?
        } else {
            crate::elementwise::blockq::BlockqGemvKernels::for_context(&ctx)?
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
        crate::elementwise::blockq::blockq_gemv_batched(
            &kernels, &stream, dtype, &dw, &ds, &dx, &dout, experts as u32, n as u32, k as u32,
        )
    }
    fn flash_attention_window(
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
        let kernels = crate::attention::flash_splitq::FlashSplitQKernels::for_context(&ctx)?;
        crate::attention::flash_splitq::flash_splitq_window_u8(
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

    fn flash_attention_bshd(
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
        // [B, S, H, D].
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
            let k8 = crate::attention::flash_fp8::FlashFp8Kernels::for_dtype(&ctx, dtype)?;
            return crate::attention::flash_fp8::flash_fp8_bshd(
                &k8, &stream, (q_buf.slice(), 0), (k_buf.slice(), 0), (v_buf.slice(), 0), out_buf.slice_mut(), b, h, s_q, s_kv, scale, true,
            );
        }
        let kernels = crate::attention::flash_splitq::FlashSplitQKernels::for_context(&ctx)?;
        crate::attention::flash_splitq::flash_splitq_u8(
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

    fn kv_append(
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
        let kernels = crate::elementwise::kv_append::KvAppendKernels::for_context(&ctx)?;
        let src_buf = src_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda kv_append: src non-cuda"))?;
        let dst_buf = dst_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda kv_append: dst non-cuda"))?;
        crate::elementwise::kv_append::append_u8(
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

    fn rope_apply_dev(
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
        let kernels = crate::elementwise::rope::RopeKernels::for_context(&ctx)?;
        // Одна позиция на батч или своя на строку батча (CFG-декод).
        let sp_off = sp_lo.byte_offset();
        let n_pos = sp_lo.numel().clamp(1, b.max(1));
        let sp_view = unsafe {
            sp_buf
                .slice()
                .slice(sp_off..sp_off + 4 * n_pos)
                .transmute::<u32>(n_pos)
                .ok_or_else(|| SynaptixError::Cuda("rope_apply_dev: transmute start_pos".into()))?
        };
        crate::elementwise::rope::apply_partial_u8_dev(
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

    fn kv_append_dev(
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
        let kernels = crate::elementwise::kv_append::KvAppendKernels::for_context(&ctx)?;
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
        crate::elementwise::kv_append::append_u8_dev(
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
    fn flash_attention_window_dev(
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
        let kernels = crate::attention::flash_splitq::FlashSplitQKernels::for_context(&ctx)?;
        crate::attention::flash_splitq::flash_splitq_window_u8_dev(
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

    fn flash_attention_dev(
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
        // split_k фиксирован на граф (launch config не должен зависеть от активной
        // длины KV — иначе capture невалиден): берём по физической ёмкости.
        let rows = (b * nh * t_q) as u32;
        let split_k = {
            let occ = (128 / rows.max(1)).max(1);
            let long = t_stride.div_ceil(2048);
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
        let kernels = crate::attention::flash_decode::FlashDecodeKernels::for_context(&ctx)?;
        crate::attention::flash_decode::flash_decode_u8_dev(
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

    fn flash_attention_prefill_dev(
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
        // t_stride через тот же derive что в flash_attention_dev — physical T-row stride
        // strided view'а на preallocated [B,nkv,max_seq,hd]; контролируем что k/v идут
        // через KV-кэш, а не свежий contiguous (последний случай для prefill — наоборот,
        // запрещён: device-resident-Tkv нужен именно с preallocated max_seq).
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
        let kernels = crate::attention::flash_splitq::FlashSplitQKernels::for_context(&ctx)?;
        if d == 512 {
            return crate::attention::flash_splitq::flash_splitq_hd512_u8(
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
                crate::attention::flash_splitq::Hd512Tkv::Device(tc_buf.slice(), tc_lo.byte_offset()),
                b as u32,
                nh as u32,
                nkv as u32,
                t_q as u32,
                scale,
                causal,
                t_stride,
            );
        }
        crate::attention::flash_splitq::flash_splitq_u8_dev(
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

    fn kv_append_quant_mxfp8_dev(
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
        let kernels = crate::elementwise::mxfp8_kv::MxFp8KvKernels::for_context(&ctx)?;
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
        crate::elementwise::mxfp8_kv::quant_append_mxfp8_u8_dev(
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
    fn flash_attention_mxfp8kv_dev(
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
        // GQA-групповое v2-ядро (sm_120a): KV читается один раз на группу голов,
        // деквант E4M3 аппаратным cvt. Недоступно/чужая форма → скалярный путь.
        if crate::attention::flash_decode_mxfp8_v2::v2_shape_ok(
            d as u32,
            t_q as u32,
            q_dtype,
            k_lo.byte_offset(),
            v_lo.byte_offset(),
        ) {
            if let Some(k2) =
                crate::attention::flash_decode_mxfp8_v2::FlashDecodeMxfp8V2Kernels::try_for_context(&ctx)
            {
                return crate::attention::flash_decode_mxfp8_v2::flash_decode_mxfp8_v2_u8_dev(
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
        let kernels = crate::attention::flash_decode::FlashDecodeKernels::for_context(&ctx)?;
        crate::attention::flash_decode::flash_decode_mxfp8_u8_dev(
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

    fn embed_gather(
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
        let kernels = crate::embed::EmbedKernels::for_context(&ctx)?;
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
        crate::embed::embed_gather_u8(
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

    fn nvfp4_repack(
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
        let kernels = crate::best_cu::gemv::gemv_nvfp4::Nvfp4MmaGemvShufKernels::for_context(&ctx)?;
        let src_slice = src.slice();
        let dst = out
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("nvfp4_repack: приёмник не на карте"))?;
        let mut dst_slice = dst.slice_mut();
        crate::best_cu::gemv::gemv_nvfp4::nvfp4_w_repack(
            &kernels,
            &stream,
            &src_slice,
            &mut dst_slice,
            n as u32,
            k as u32,
        )
    }

    fn moe_combine(
        &self,
        y: (&Storage, &Layout),
        inv: (&Storage, &Layout),
        w: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        t: usize,
        k: usize,
        d: usize,
        _stream: &Stream,
    ) -> Result<()> {
        let (y_st, y_lo) = y;
        if !y_lo.is_contiguous() || !inv.1.is_contiguous() || !w.1.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        if inv.1.dtype() != DType::U32 || w.1.dtype() != DType::F32 {
            return Err(SynaptixError::Unsupported("moe_combine: inv должен быть U32, w — F32"));
        }
        let y_buf = y_st.as_cuda().ok_or(SynaptixError::Unsupported("moe_combine: y non-cuda"))?;
        let ord = y_buf.ordinal();
        let ctx = synaptix_core::device::cuda::get(ord)?;
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::fused::moe_dispatch::MoeDispatchKernels::for_context(&ctx)?;
        let inv_buf = inv.0.as_cuda().ok_or(SynaptixError::Unsupported("moe_combine: inv non-cuda"))?;
        let w_buf = w.0.as_cuda().ok_or(SynaptixError::Unsupported("moe_combine: w non-cuda"))?;
        let out_buf = out.0.as_cuda_mut().ok_or(SynaptixError::Unsupported("moe_combine: out non-cuda"))?;
        crate::fused::moe_dispatch::moe_combine_u8(
            &kernels,
            &stream,
            y_lo.dtype(),
            y_buf.slice(),
            inv_buf.slice(),
            w_buf.slice(),
            out_buf.slice_mut(),
            t as u32,
            k as u32,
            d as u32,
        )
    }

    fn nvfp4_gemm_grouped(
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
            crate::best_cu::gemm::gemm_nvfp4::Nvfp4MmaGemmShufKernels::for_context_bf16(&ctx)?
        } else {
            crate::best_cu::gemm::gemm_nvfp4::Nvfp4MmaGemmShufKernels::for_context(&ctx)?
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
        crate::best_cu::gemm::gemm_nvfp4::nvfp4_mma_gemm_shuf_2dr_grouped_view(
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

    fn nvfp4_gemv_batched(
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
        let kernels = crate::best_cu::gemv::gemv_nvfp4::Nvfp4MmaGemvShufKernels::for_context(&ctx)?;

        // Адреса буферов собираем на хосте и разом отправляем на карту: ядро
        // выбирает эксперта по blockIdx.z и читает свой указатель.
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
        // Упакованная активация лежит построчно: строка `row` начинается с
        // `row · k/2` байт. Масштабы живут в tile-раскладке, для них смещение
        // считается отдельно и уезжает в ядро.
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

        // Смещение строки внутри tile масштабов — та же раскладка, что пишет
        // квантователь: `(outer % 32) * 16 + (outer / 32) * 4`.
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
        crate::best_cu::gemv::gemv_nvfp4::nvfp4_mma_gemv_shuf_f16_batched(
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
    fn quant_gemm_grouped(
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
        let fp8 = prefer_fp8 && crate::caps::DeviceCaps::for_context(&ctx).fp8_mma();
        let bm = if fp8 { crate::elementwise::blockq::gg8_bm(segments) } else { crate::elementwise::blockq::GG_BM };
        let tiles = crate::elementwise::blockq::grouped_tiles(segments, bm);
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
            // Активация — в MXFP8 один раз на строку x (до сбора по парам).
            let kernel = crate::elementwise::blockq::GroupedGemmFp8Kernel::for_context(&ctx, dtype, bf16, bm)?;
            let qk = if bf16 {
                crate::elementwise::quant::Mxfp8QuantKernels::for_context_bf16(&ctx)?
            } else {
                crate::elementwise::quant::Mxfp8QuantKernels::for_context(&ctx)?
            };
            let n_el = x_len * k;
            let x_view = unsafe { xb.slice().transmute::<half::f16>(n_el) }
                .ok_or_else(|| SynaptixError::Cuda("quant_gemm_grouped: transmute x".into()))?;
            let mut xq = unsafe { stream.alloc::<u8>(n_el.max(1)) }
                .map_err(|e| SynaptixError::Cuda(format!("quant_gemm_grouped: буфер кванта: {e:?}")))?;
            let mut xs = unsafe { stream.alloc::<u8>((n_el / 32).max(1)) }
                .map_err(|e| SynaptixError::Cuda(format!("quant_gemm_grouped: буфер масштабов: {e:?}")))?;
            crate::elementwise::quant::mxfp8_quant_natural(&qk, &stream, &x_view, &mut xq, &mut xs, x_len as u32, k as u32)?;
            return crate::elementwise::blockq::blockq_gemm_grouped_fp8(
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
        let kernel = crate::elementwise::blockq::GroupedGemmKernel::for_context(&ctx, dtype, bf16)?;
        crate::elementwise::blockq::blockq_gemm_grouped(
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

    fn quant_gemv_indexed(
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
            crate::elementwise::blockq::BlockqGemvKernels::for_context_bf16(&ctx)?
        } else {
            crate::elementwise::blockq::BlockqGemvKernels::for_context(&ctx)?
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
        crate::elementwise::blockq::blockq_gemv_indexed(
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

    fn nvfp4_gemv_indexed(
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
        let kernels = crate::best_cu::gemv::gemv_nvfp4::Nvfp4MmaGemvShufKernels::for_context(&ctx)?;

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

        // Скретч под четыре массива указателей и смещения строк. Аллокация
        // graph-ordered: под захватом она уходит в граф вместе с ядрами.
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

        // Таблицы адресов и индексы лежат байтами в общих буферах — читаем их
        // как u64/u32; выравнивание гарантировано аллокатором пула.
        let wt_view = unsafe { wt.slice().transmute::<u64>(experts) }
            .ok_or_else(|| SynaptixError::Cuda("nvfp4_gemv_indexed: transmute таблицы".into()))?;
        let st_view = unsafe { st_buf.slice().transmute::<u64>(experts) }
            .ok_or_else(|| SynaptixError::Cuda("nvfp4_gemv_indexed: transmute масштабов".into()))?;
        let idx_view = unsafe { idx_buf.slice().transmute::<u32>(pairs) }
            .ok_or_else(|| SynaptixError::Cuda("nvfp4_gemv_indexed: transmute idx".into()))?;
        crate::best_cu::gemv::gemv_nvfp4::nvfp4_expert_ptr_gather(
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
        crate::best_cu::gemv::gemv_nvfp4::nvfp4_mma_gemv_shuf_f16_batched_views(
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


    // ── Слитые ядра шага декода ─────────────────────────────────────────

    #[allow(clippy::too_many_arguments)]
    fn dec_attn_tail(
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
        use crate::fused::llm_decode::{self as ld, Nvfp4Out};
        let (ctx, stream) = ctx_stream_of(attn_out, "dec_attn_tail")?;
        let k = ld::LlmDecodeKernels::for_context(&ctx)?;
        let bf16 = match dtype {
            DType::BF16 => true,
            DType::F16 => false,
            _ => return Err(SynaptixError::Unsupported("dec_attn_tail: dtype F16|BF16")),
        };
        // Выходы по позиции: 0 → a, 1 → b (квант-пара или строка), 2 → c (строка).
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
                },
                DecNormOut::Mxfp8 { packed, scales } => Nvfp4Out {
                    w,
                    packed: dptr(packed, 0, "dec_attn_tail: mx packed")?,
                    scales: dptr(scales, 0, "dec_attn_tail: mx scales")?,
                    bf16: 0,
                    mx: true,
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
    fn dec_ffn_tail(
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
        use crate::fused::llm_decode as ld;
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
    fn dec_geglu_quant_nvfp4(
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
        use crate::fused::llm_decode::{self as ld, TopkArgs};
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

    fn dec_geglu(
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
        use crate::fused::llm_decode::{self as ld, TopkArgs};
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

    fn dec_router_logits(
        &self,
        dtype: DType,
        w: &Storage,
        x: (&Storage, usize),
        out: &mut Storage,
        e: usize,
        h: usize,
        _stream: &Stream,
    ) -> Result<()> {
        use crate::fused::llm_decode as ld;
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

    fn quant_gemv_grouped(
        &self,
        groups: &[(&Storage, Option<&Storage>, usize)],
        dtype: DType,
        k: usize,
        x: (&Storage, usize),
        out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        use crate::elementwise::blockq::{self as bq, GemvGroupPtr};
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

    fn quant_gemv_indexed_acc(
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
        use crate::elementwise::blockq as bq;
        let bf16 = match x.1 {
            DType::F16 => false,
            DType::BF16 => true,
            _ => return Err(SynaptixError::Unsupported("quant_gemv_indexed_acc: x только F16/BF16")),
        };
        let (ctx, stream) = ctx_stream_of(w_table, "quant_gemv_indexed_acc")?;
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

    fn quant_gemv_indexed_swiglu(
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
        use crate::elementwise::blockq as bq;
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
    fn dec_attn_prep(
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
        max_seq: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        q_stride: usize,
        eps: f32,
        _stream: &Stream,
    ) -> Result<()> {
        use crate::fused::llm_decode as ld;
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
        )
    }

    fn dec_gemv_grouped(
        &self,
        groups: &[(&QuantWeight, usize)],
        x_packed: &Storage,
        x_scales: &Storage,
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
            Some((w, x, logits, e)) => crate::best_cu::gemv::gemv_nvfp4::RouterRows {
                w: dptr(w, 0, "dec_gemv_grouped: роутер w")?,
                x: dptr(x, 0, "dec_gemv_grouped: роутер x")?,
                logits: dptr(logits, 0, "dec_gemv_grouped: логиты")?,
                rows: e as u32,
            },
            None => crate::best_cu::gemv::gemv_nvfp4::RouterRows::default(),
        };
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
            DType::NVFP4 => {
                use crate::best_cu::gemv::gemv_nvfp4::{self as gv, GemvGroup};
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
                    gs.push(GemvGroup { w_shuf: wa, scales: sa, out: out_base + *off as u64, n: w.n() as u32 });
                }
                gv::nvfp4_gemv_grouped_splitk(&kernels, &stream, &gs, &xp.slice().slice(..), &xs.slice().slice(..), k as u32, router_rows)
            }
            DType::MXFP8 if router_rows.rows > 0 => {
                Err(SynaptixError::Unsupported("dec_gemv_grouped: роутер только в NVFP4-запуске"))
            }
            DType::MXFP8 => {
                use crate::best_cu::gemv::gemv_mxfp8::{self as gm, MxGemvGroup};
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
    fn dec_gemv_indexed(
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
        use crate::best_cu::gemv::gemv_nvfp4::{self as gv, IndexedEpilogue};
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
    fn dec_flash_gqa(
        &self,
        dtype: DType,
        q: &Storage,
        k: &Storage,
        v: &Storage,
        kv_scales: Option<(&Storage, &Storage)>,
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
        use crate::attention::flash_decode_gqa as fg;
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

    fn dec_flash_gqa_supported(&self, hd: usize, nrep: usize, kv_mx: bool) -> bool {
        let Ok(ctx) = synaptix_core::device::cuda::get(0) else { return false };
        crate::attention::flash_decode_gqa::FlashDecodeGqaKernels::for_context(&ctx)
            .map(|k| k.supports(hd as u32, nrep as u32, kv_mx))
            .unwrap_or(false)
    }


    fn embed_gather_mxfp8(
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
        let kernels = crate::embed::EmbedKernels::for_context(&ctx)?;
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
        crate::embed::embed_gather_mxfp8(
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

    fn kv_append_quant_mxfp8(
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
        let kernels = crate::elementwise::mxfp8_kv::MxFp8KvKernels::for_context(&ctx)?;
        let src_buf = src_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda kv_quant mxfp8: src non-cuda"))?;
        let dst_buf = dst_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda kv_quant mxfp8: dst non-cuda"))?;
        let sc_buf = sc_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda kv_quant mxfp8: scale non-cuda"))?;
        crate::elementwise::mxfp8_kv::quant_append_mxfp8_u8(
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

    #[allow(clippy::too_many_arguments)]
    fn flash_attention_mxfp8kv(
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
        // t_stride из K-layout (physical T-row stride preallocated MXFP8-буфера).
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
        // Scale-layout [B,NKV,T,D/32]: physical T-stride = t_stride·nb (тот же max_seq),
        // блочная ось nb — contiguous (s[3]==1).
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

        // Малые Tq (decode Tq=1, MTP-verify 2..8) + hd∈{128,256} + F16/BF16 q:
        // GQA-групповое v2-ядро (sm_120a; недоступно → фолбэк ниже). WMMA-путь
        // для Tq=2..8 на длинном контексте не годится: grid = B·NH блоков, каждый
        // сканирует весь Tkv (замер 47k: 45 мс/слой против 0,2 мс у v2).
        if crate::attention::flash_decode_mxfp8_v2::v2_shape_ok(
            d as u32,
            t_q as u32,
            q_dtype,
            k_lo.byte_offset(),
            v_lo.byte_offset(),
        ) {
            if let Some(k2) =
                crate::attention::flash_decode_mxfp8_v2::FlashDecodeMxfp8V2Kernels::try_for_context(&ctx)
            {
                return crate::attention::flash_decode_mxfp8_v2::flash_decode_mxfp8_v2_u8(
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
        // Prefill (Tq>8) + hd∈{128,256}: split-Q с cp.async-подвозом сырых
        // тайлов и f16-деквантом в smem; фолбэк — старый WMMA-путь (BM=16,
        // серийный softmax; на 47k давал 135 мс/слой против ~0,5 мс у split-Q).
        if t_q > 1
            && crate::attention::flash_mxfp8_splitq::splitq_shape_ok(
                d as u32,
                q_dtype,
                k_lo.byte_offset(),
                v_lo.byte_offset(),
                ks_lo.byte_offset(),
                vs_lo.byte_offset(),
            )
        {
            if let Some(k2) =
                crate::attention::flash_mxfp8_splitq::FlashMxfp8SplitqKernels::try_for_context(&ctx)
            {
                return crate::attention::flash_mxfp8_splitq::flash_mxfp8_splitq_u8(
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
        // Prefill (Tq>1) + hd∈{128,256}: MXFP8 tensor-core (block-dequant в smem
        // → WMMA). Decode (Tq=1) и прочие формы: scalar split-K flash_decode_mxfp8.
        if t_q > 1 && (d == 128 || d == 256) {
            let kernels =
                crate::attention::flash_mxfp8_prefill::FlashMxfp8PrefillKernels::for_context(&ctx)?;
            return crate::attention::flash_mxfp8_prefill::flash_mxfp8_prefill_u8(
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
        let kernels = crate::attention::flash_decode::FlashDecodeKernels::for_context(&ctx)?;
        crate::attention::flash_decode::flash_decode_mxfp8_u8(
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
    fn linear_attn_decode_step(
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
        let conv_kernels = crate::conv::causal_conv1d::CausalConv1dKernels::for_context(&ctx)?;
        let prep_kernels =
            crate::attention::linear_attn_raw::LinearAttnRawKernels::for_context(&ctx)?;
        let gdr_kernels = crate::ssm::gated_delta_rule::GatedDeltaRuleKernels::for_context(&ctx)?;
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
        crate::attention::linear_decode::linear_attn_decode_step_u8_dev(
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
    fn linear_attn_chunk_prefill(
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
        let conv_kernels = crate::conv::causal_conv1d::CausalConv1dKernels::for_context(&ctx)?;
        let prep_kernels =
            crate::attention::linear_attn_raw::LinearAttnRawKernels::for_context(&ctx)?;
        let cfk = crate::attention::chunk_fla::ChunkFlaKernels::for_context(&ctx)?;
        let csk = crate::scan::chunk_scan::ChunkScanKernels::for_context(&ctx)?;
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
        crate::attention::linear_prefill::linear_attn_chunk_prefill_u8_dev(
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
    fn gated_delta_rule_prefill(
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
        let cfk = crate::attention::chunk_fla::ChunkFlaKernels::for_context(&ctx)?;
        let csk = crate::scan::chunk_scan::ChunkScanKernels::for_context(&ctx)?;

        let (n_qk, n_v, n_g, n_state) = (bh * t * hk, bh * t * hv, bh * t, bh * hk * hv);

        // storage (u8-байты F32) → owned CudaSlice<f32> (оркестратор берёт владеющие
        // слайсы; copy дёшев dtod относительно скана). transmute u8→f32 — как в reduce.rs.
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

        crate::scan::chunk_scan::chunk_gated_delta_rule(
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

        // state_o → ssm_state storage; out_o → out storage.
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

    fn conv2d(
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
        let kernels = crate::conv::conv2d::Conv2dKernels::for_context(&ctx)?;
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
        crate::conv::conv2d::run_conv2d_u8(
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

    fn conv3d(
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
        let kernels = crate::conv::conv3d::Conv3dKernels::for_context(&ctx)?;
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
        crate::conv::conv3d::run_conv3d_u8(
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

    fn im2col(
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
        let kernels = crate::conv::im2col::Im2colKernels::for_context(&ctx)?;
        let in_slice = in_buf.slice();
        let in_off = in_lo.byte_offset();
        let col_buf = col_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda im2col: col non-cuda"))?;
        crate::conv::im2col::run_im2col_u8(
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

    fn group_norm(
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
        // NHWC: x=[B,H,W,C] → C=last, HW=средние. NCHW: [B,C,...] → C=d[1], HW=rest.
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
        // bias без weight не поддержан ядром (gamma/beta вместе).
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
        let kernels = crate::reduction::groupnorm::GroupNormKernels::for_context(&ctx)?;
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
        crate::reduction::groupnorm::run_u8(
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

    fn pixel_norm(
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
        let kernels = crate::reduction::pixelnorm::PixelNormKernels::for_context(&ctx)?;
        let x_slice = x_buf.slice();
        let x_off = x_lo.byte_offset();
        let out_buf = out_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda pixel_norm: out non-cuda"))?;
        crate::reduction::pixelnorm::run_u8(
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

    fn nchw_to_nhwc(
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
        let kernels = crate::conv::nchw_nhwc::NchwNhwcKernels::for_context(&ctx)?;
        let s_slice = s_buf.slice();
        let s_off = s_lo.byte_offset();
        let d_buf = d_st.as_cuda_mut().ok_or(SynaptixError::Unsupported(
            "cuda nchw_to_nhwc: dst non-cuda",
        ))?;
        crate::conv::nchw_nhwc::run_nchw_to_nhwc_u8(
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

    fn nhwc_to_nchw(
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
        // параметры ядра — NCHW-размеры выхода
        let d = d_lo.dims();
        let (b, c, h, w) = (d[0], d[1], d[2], d[3]);
        let s_buf = s_st.as_cuda().ok_or(SynaptixError::Unsupported(
            "cuda nhwc_to_nchw: src non-cuda",
        ))?;
        let ctx = s_buf.device().clone();
        let ord = s_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::conv::nchw_nhwc::NchwNhwcKernels::for_context(&ctx)?;
        let s_slice = s_buf.slice();
        let s_off = s_lo.byte_offset();
        let d_buf = d_st.as_cuda_mut().ok_or(SynaptixError::Unsupported(
            "cuda nhwc_to_nchw: dst non-cuda",
        ))?;
        crate::conv::nchw_nhwc::run_nhwc_to_nchw_u8(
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

    fn conv2d_implicit_nhwc(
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
        if !matches!(dtype, DType::F16 | DType::BF16) {
            return Err(SynaptixError::Unsupported("conv2d_implicit: dtype F16/BF16"));
        }
        if f_lo.dtype() != dtype {
            return Err(SynaptixError::Unsupported("conv2d_implicit: filter dtype"));
        }
        if in_lo.dims().len() != 4 || f_lo.dims().len() != 4 || out_lo.dims().len() != 4 {
            return Err(SynaptixError::Unsupported("conv2d_implicit: rank != 4"));
        }
        // вход: contiguous-strides достаточно — offset-слайс (conv3d kd-окно)
        // легален, byte_offset уходит в ядро; фильтр — строго contiguous.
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
        let kernels = crate::conv::implicit_conv::ImplicitConvKernels::for_context(&ctx)?;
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
        crate::conv::implicit_conv::run_conv2d_implicit_nhwc_u8(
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

    fn conv_epilogue(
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
        let kernels = crate::conv::epilogue::ConvEpilogueKernels::for_context(&ctx)?;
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
        crate::conv::epilogue::run_conv_epilogue_u8(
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

    fn geglu_split(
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
        let kernels = crate::fused::geglu_split::GegluSplitKernels::for_context(&ctx)?;
        let in_slice = in_buf.slice();
        let in_off = in_lo.byte_offset();
        let out_buf = out_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda geglu_split: out non-cuda"))?;
        crate::fused::geglu_split::run_geglu_split_u8(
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

    fn snake(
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
        let kernels = crate::elementwise::activations::ActivationsKernels::for_context(&ctx)?;
        let out_buf = out_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda snake: out non-cuda"))?;
        crate::elementwise::activations::run_snake_u8(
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

    fn upsample_nearest2x(
        &self,
        input: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        _stream: &Stream,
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
        let (b, c, h, w) = (d[0], d[1], d[2], d[3]);
        let in_buf = in_st
            .as_cuda()
            .ok_or(SynaptixError::Unsupported("cuda upsample2x: in non-cuda"))?;
        let ctx = in_buf.device().clone();
        let ord = in_buf.ordinal();
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let kernels = crate::conv::upsample::Upsample2xKernels::for_context(&ctx)?;
        let in_slice = in_buf.slice();
        let in_off = in_lo.byte_offset();
        let out_buf = out_st
            .as_cuda_mut()
            .ok_or(SynaptixError::Unsupported("cuda upsample2x: out non-cuda"))?;
        crate::conv::upsample::run_upsample2x_u8(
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
            dtype,
        )
    }

    fn reduce(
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
        let kernels = crate::kernels::reduce::ReduceKernels::for_context(&ctx)?;
        crate::kernels::reduce::run_reduce(&kernels, op, src, dst, dims)
    }
}

/// FP8-внимание вместо bf16: включено для потока (`set_attention_fp8`),
/// bf16, head_dim 128, без маски и GQA, обе последовательности ≥ 256.
fn fp8_attention_applies(dtype: DType, d: usize, causal: bool, h: usize, hkv: usize, s_q: usize, s_kv: usize) -> bool {
    synaptix_core::precision::attention_fp8() && matches!(dtype, DType::BF16 | DType::F16) && d == 128 && !causal && h == hkv && s_q >= 256 && s_kv >= 256
}

/// До скольких строк линейный слой считается GEMV по строкам.
fn mxfp8_gemv_a16_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SYN_MXFP8_GEMV_A16").as_deref() != Ok("0"))
}

fn small_m_gemv_rows() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("SYN_LINEAR_GEMV_ROWS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4))
}
