use std::sync::Arc;
use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};
use synaptix_core::stream::Stream;
use synaptix_core::tensor::layout::Layout;
use synaptix_core::tensor::storage::Storage;
use super::*;

impl CudaBackend {

    pub(super) fn inkling2_launch_impl(&self, device: synaptix_core::device::Device, kernel: &str, a: &synaptix_core::backend::Ink2Launch, grid: (u32, u32, u32), block: u32) -> Result<()> {
        let synaptix_core::device::Device::Cuda(ord) = device else {
            return Err(SynaptixError::Unsupported("inkling2_launch: не CUDA"));
        };
        let ctx = synaptix_core::device::cuda::get(ord)?;
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let k = crate::models::inkling2::Inkling2Kernels::for_context(&ctx)?;
        k.launch(&stream, kernel, a, grid, block)
    }

    pub(super) fn hy4_launch_impl(&self, device: synaptix_core::device::Device, kernel: &str, a: &synaptix_core::backend::Ink2Launch, grid: (u32, u32, u32), block: u32) -> Result<()> {
        let synaptix_core::device::Device::Cuda(ord) = device else {
            return Err(SynaptixError::Unsupported("hy4_launch: не CUDA"));
        };
        let ctx = synaptix_core::device::cuda::get(ord)?;
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        crate::models::hy4::Hy4Kernels::launch_any(&ctx, &stream, kernel, a, grid, block)
    }

    pub(super) fn moe_shared_fused_impl(&self, device: synaptix_core::device::Device, a: &synaptix_core::backend::SeLaunch) -> Result<()> {
        let synaptix_core::device::Device::Cuda(ord) = device else {
            return Err(SynaptixError::Unsupported("moe_shared_fused: не CUDA"));
        };
        let ctx = synaptix_core::device::cuda::get(ord)?;
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let k = crate::models::qwen4::Qwen4DecodeKernels::for_context(&ctx)?;
        crate::models::qwen4::se_fused(&k, &stream, a)
    }

    pub(super) fn qwen4_hc_fused_impl(&self, device: synaptix_core::device::Device, a: &synaptix_core::backend::HcLaunch) -> Result<()> {
        let synaptix_core::device::Device::Cuda(ord) = device else {
            return Err(SynaptixError::Unsupported("qwen4_hc_fused: не CUDA"));
        };
        let ctx = synaptix_core::device::cuda::get(ord)?;
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let k = crate::models::qwen4::Qwen4DecodeKernels::for_context(&ctx)?;
        crate::models::qwen4::hc_fused(&k, &stream, a)
    }

    pub(super) fn moe_zc_lru_impl(&self, device: synaptix_core::device::Device, a: &synaptix_core::backend::ZcLaunch) -> Result<()> {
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

        let prefetch = (a._pad & 1) != 0;
        let bf16 = (a._pad & 2) != 0;
        let copy_only_loader = (a._pad & 8) != 0;
        let prep_only = (a._pad & 16) != 0;
        let stream = if prefetch || copy_only_loader {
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
                    let m = crate::runtime::compile::compile_module(&ctx, crate::ops::moe::zc_stage::SRC, "moe_zc_stage.cu")?;
                    let l = crate::runtime::compile::load_fn(&m, "zc_lru")?;
                    let c = crate::runtime::compile::load_fn(&m, "zc_copy")?;
                    let r = crate::runtime::compile::load_fn(&m, "zc_router")?;
                    let rb = crate::runtime::compile::load_fn(&m, "zc_router_bf16")?;
                    let t = crate::runtime::compile::load_fn(&m, "zc_topk")?;
                    let lw = crate::runtime::compile::load_fn(&m, "zc_lru_w")?;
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
        if !copy_only_loader {
            if a.router_w != 0 {
                if a.experts > 1024 || a.k == 0 || a.k > 64 || a.h % 4 != 0 || a.rows * a.k != a.pairs {
                    return Err(SynaptixError::Unsupported("moe_zc_lru: форма роутера"));
                }
                let mut b = stream.launch_builder(if bf16 { &router_bf16 } else { &router });
                b.arg(&arg);
                unsafe { b.launch(cudarc::driver::LaunchConfig { grid_dim: (a.experts.div_ceil(4), a.rows, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }
                    .map_err(|e| SynaptixError::Cuda(format!("launch zc_router: {e:?}")))?;
                let mut b = stream.launch_builder(&topk);
                b.arg(&arg);
                unsafe { b.launch(cudarc::driver::LaunchConfig { grid_dim: (a.rows, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }
                    .map_err(|e| SynaptixError::Cuda(format!("launch zc_topk: {e:?}")))?;
            }

            let serial = prefetch || a.pairs > 32;
            let mut b = stream.launch_builder(if serial { &lru } else { &lru_w });
            b.arg(&arg);
            unsafe { b.launch(cudarc::driver::LaunchConfig { grid_dim: (1, 1, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 }) }
                .map_err(|e| SynaptixError::Cuda(format!("launch zc_lru: {e:?}")))?;
        }
        if !prep_only {
            let copy_grid_y = if copy_only_loader { 4 } else { 16 };
            let mut b = stream.launch_builder(&copy);
            b.arg(&arg);
            unsafe { b.launch(cudarc::driver::LaunchConfig { grid_dim: (a.pairs, copy_grid_y, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }
                .map_err(|e| SynaptixError::Cuda(format!("launch zc_copy: {e:?}")))?;
        }
        Ok(())
    }

    pub(super) fn train_op_impl(
        &self,
        op: synaptix_core::backend::train::TrainOp,
        inputs: &[(&Storage, &Layout)],
        outputs: &mut [(&mut Storage, &Layout)],
        _stream: &Stream,
    ) -> Result<()> {
        crate::train::run_train_op(op, inputs, outputs)
    }

    pub(super) fn hc_mix_impl(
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
        let k = crate::models::qwen4::Qwen4DecodeKernels::for_context(&ctx)?;
        let (uo, no, oo) = (up.1.byte_offset(), normed.1.byte_offset(), out.1.byte_offset());
        let ob = out.0.as_cuda_mut().ok_or(SynaptixError::Unsupported("hc_mix: out non-cuda"))?;
        crate::models::qwen4::hc_mix_f16(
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

    pub(super) fn hc_inject_impl(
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
        let k = crate::models::qwen4::Qwen4DecodeKernels::for_context(&ctx)?;
        let (ho, bo, wo, oo) =
            (hyper.1.byte_offset(), block.1.byte_offset(), w.1.byte_offset(), out.1.byte_offset());
        let ob = out.0.as_cuda_mut().ok_or(SynaptixError::Unsupported("hc_inject: out non-cuda"))?;
        crate::models::qwen4::hc_inject_f16(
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

    pub(super) fn moe_combine_impl(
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
        let kernels = crate::ops::moe::dispatch::MoeDispatchKernels::for_context(&ctx)?;
        let inv_buf = inv.0.as_cuda().ok_or(SynaptixError::Unsupported("moe_combine: inv non-cuda"))?;
        let w_buf = w.0.as_cuda().ok_or(SynaptixError::Unsupported("moe_combine: w non-cuda"))?;
        let out_buf = out.0.as_cuda_mut().ok_or(SynaptixError::Unsupported("moe_combine: out non-cuda"))?;
        crate::ops::moe::dispatch::moe_combine_u8(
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

}
