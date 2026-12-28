mod attention;
mod decode;
mod gemm;
mod memory;
mod models;
mod norm_rope;
mod quant;
mod conv;
mod kv;
mod moe_gemm;
mod ssm;

use std::sync::Arc;
use once_cell::sync::OnceCell;
use synaptix_core::backend::{Backend, BinaryOp, ReduceOp, UnaryOp};
use synaptix_core::device::{Device, DeviceKind};
use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};
use synaptix_core::stream::Stream;
use synaptix_core::tensor::layout::Layout;
use synaptix_core::tensor::quant::QuantWeight;
use synaptix_core::tensor::storage::Storage;

pub struct CudaBackend;

static CUDA_BACKEND: OnceCell<CudaBackend> = OnceCell::new();

pub fn cuda_backend() -> &'static dyn Backend {
    CUDA_BACKEND.get_or_init(|| CudaBackend)
}

pub fn ensure_registered() {
    synaptix_core::backend::registry::register_backend(DeviceKind::Cuda, cuda_backend());
}

pub(super) fn require_quant_native(st: &Storage, dtype: DType, what: &'static str) -> Result<()> {
    let buf = st.as_cuda().ok_or(SynaptixError::Unsupported(what))?;
    if crate::runtime::caps::DeviceCaps::for_context(buf.device()).quant_native(dtype) {
        Ok(())
    } else {
        Err(SynaptixError::Unsupported(what))
    }
}

pub(super) fn stream_is_capturing(stream: &std::sync::Arc<cudarc::driver::CudaStream>) -> bool {
    matches!(
        stream.capture_status(),
        Ok(cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE)
    )
}

pub(super) fn ask_caches(device: Device, attempt: u32, n_bytes: usize) {
    const MIN_RECLAIM: usize = 512 * 1024 * 1024;
    if attempt == 0 {
        return;
    }
    let ask = n_bytes.max(MIN_RECLAIM).saturating_mul(attempt as usize);
    synaptix_core::memory::reclaim::reclaim(device, ask);
}

pub(super) fn dptr(st: &Storage, off: usize, what: &str) -> Result<u64> {
    let a = st
        .device_address()
        .ok_or_else(|| SynaptixError::Cuda(format!("{what}: буфер не на карте")))?;
    Ok(a + off as u64)
}

pub(super) fn dptr_opt(st: Option<&Storage>, what: &str) -> Result<u64> {
    match st {
        Some(s) => dptr(s, 0, what),
        None => Ok(0),
    }
}

pub(super) fn ctx_stream_of(
    st: &Storage,
    what: &str,
) -> Result<(Arc<cudarc::driver::CudaContext>, Arc<cudarc::driver::CudaStream>)> {
    let buf = st
        .as_cuda()
        .ok_or_else(|| SynaptixError::Cuda(format!("{what}: буфер не на карте")))?;
    let ord = buf.ordinal();
    Ok((synaptix_core::device::cuda::get(ord)?, synaptix_core::device::cuda::default_stream(ord)?))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn act_mul_quant_nvfp4_cuda(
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
            DType::F16 => crate::ops::quant::mxfp8::Nvfp4QuantKernels::for_context(&ctx)?,
            DType::BF16 => crate::ops::quant::mxfp8::Nvfp4QuantKernels::for_context_bf16(&ctx)?,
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
        crate::ops::quant::mxfp8::silu_mul_quantize_nvfp4_u8(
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
        self.device_kind_impl()
    }
    fn quant_native(&self, dtype: DType, device: Device) -> bool {
        self.quant_native_impl(dtype, device)
    }
    fn alloc_zeros(&self, n_bytes: usize, device: Device) -> Result<Storage> {
        self.alloc_zeros_impl(n_bytes, device)
    }
    fn alloc_uninit(&self, n_bytes: usize, device: Device) -> Result<Storage> {
        self.alloc_uninit_impl(n_bytes, device)
    }
    fn copy(
        &self,
        src: (&Storage, &Layout),
        dst: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        self.copy_impl(src, dst, _stream)
    }
    fn cast(
        &self,
        src: (&Storage, &Layout),
        dst: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        self.cast_impl(src, dst, _stream)
    }
    fn unary(
        &self,
        op: UnaryOp,
        src: (&Storage, &Layout),
        dst: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        self.unary_impl(op, src, dst, _stream)
    }
    fn binary(
        &self,
        op: BinaryOp,
        a: (&Storage, &Layout),
        b: (&Storage, &Layout),
        dst: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        self.binary_impl(op, a, b, dst, _stream)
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
        self.ternary_fused_impl(kind, x, b, c, dst, _stream)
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
        self.hadamard_block_impl(x, signs, dst, block_size, inverse, _stream)
    }
    fn matmul(
        &self,
        lhs: (&Storage, &Layout),
        rhs: (&Storage, &Layout),
        dst: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        self.matmul_impl(lhs, rhs, dst, _stream)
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
        self.dwconv1d_impl(input, weight, bias, out, stride, padding, transpose, _stream)
    }
    fn dwconv2d_nhwc(&self, input: (&Storage, &Layout), weight: (&Storage, &Layout), out: (&mut Storage, &Layout), k: usize, _stream: &Stream) -> Result<()> {
        let ctx = input.0.as_cuda().ok_or(SynaptixError::Unsupported("dwconv2d: input non-cuda"))?.device().clone();
        let kernels = crate::ops::conv::d2::dw::Dwconv2dKernels::for_context(&ctx)?;
        crate::ops::conv::d2::dw::run_dwconv2d(&kernels, input, weight, out, k)
    }
    fn linear_quant(
        &self,
        x: (&Storage, &Layout),
        w: &QuantWeight,
        out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        self.linear_quant_impl(x, w, out, _stream)
    }
    fn linear_quant_swiglu(
        &self,
        x: (&Storage, &Layout),
        w_gate: &QuantWeight,
        w_up: &QuantWeight,
        out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        self.linear_quant_swiglu_impl(x, w_gate, w_up, out, _stream)
    }
    fn quantize_nvfp4(
        &self,
        w: (&Storage, &Layout),
        n: usize,
        k: usize,
        _stream: &Stream,
    ) -> Result<(Storage, Storage)> {
        self.quantize_nvfp4_impl(w, n, k, _stream)
    }
    fn quantize_mxfp6(
        &self,
        w: (&Storage, &Layout),
        n: usize,
        k: usize,
        _stream: &Stream,
    ) -> Result<(Storage, Storage)> {
        self.quantize_mxfp6_impl(w, n, k, _stream)
    }
    fn mxfp6_dequant(
        &self,
        packed: (&Storage, &Layout),
        scales: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        self.mxfp6_dequant_impl(packed, scales, out, _stream)
    }
    fn quantize_mxfp8(
        &self,
        w: (&Storage, &Layout),
        n: usize,
        k: usize,
        _stream: &Stream,
    ) -> Result<(Storage, Storage)> {
        self.quantize_mxfp8_impl(w, n, k, _stream)
    }
    fn quantize_sq(
        &self,
        w: (&Storage, &Layout),
        bits: u8,
        n: usize,
        k: usize,
        _stream: &Stream,
    ) -> Result<Storage> {
        self.quantize_sq_impl(w, bits, n, k, _stream)
    }
    fn nvfp4_gemv_a16(&self, device: synaptix_core::device::Device, w: u64, s: u64, x: u64, out: u64, n: usize, k: usize, m: usize) -> Result<()> {
        self.nvfp4_gemv_a16_impl(device, w, s, x, out, n, k, m)
    }
    fn inkling2_launch(&self, device: synaptix_core::device::Device, kernel: &str, a: &synaptix_core::backend::Ink2Launch, grid: (u32, u32, u32), block: u32) -> Result<()> {
        self.inkling2_launch_impl(device, kernel, a, grid, block)
    }
    fn hy4_launch(&self, device: synaptix_core::device::Device, kernel: &str, a: &synaptix_core::backend::Ink2Launch, grid: (u32, u32, u32), block: u32) -> Result<()> {
        self.hy4_launch_impl(device, kernel, a, grid, block)
    }
    fn moe_shared_fused(&self, device: synaptix_core::device::Device, a: &synaptix_core::backend::SeLaunch) -> Result<()> {
        self.moe_shared_fused_impl(device, a)
    }
    fn qwen4_hc_fused(&self, device: synaptix_core::device::Device, a: &synaptix_core::backend::HcLaunch) -> Result<()> {
        self.qwen4_hc_fused_impl(device, a)
    }
    fn moe_zc_lru(&self, device: synaptix_core::device::Device, a: &synaptix_core::backend::ZcLaunch) -> Result<()> {
        self.moe_zc_lru_impl(device, a)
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
        self.quantize_ggml_impl(w, ty, imp, n, k, _stream)
    }
    fn nvfp4_encode_rows(&self, w: (&Storage, &Layout), a: &synaptix_core::backend::Nvfp4EncodeArgs<'_>, _stream: &Stream) -> Result<(Vec<u8>, Vec<u8>, Storage)> {
        self.nvfp4_encode_rows_impl(w, a, _stream)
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
        self.nvfp4_dequant_impl(packed, scales, out, n, k, _stream)
    }
    fn linear(
        &self,
        x: (&Storage, &Layout),
        w: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        self.linear_impl(x, w, out, _stream)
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
        self.linear_epilogue_impl(x, w, bias, residual, out, _stream)
    }
    fn train_op(
        &self,
        op: synaptix_core::backend::train::TrainOp,
        inputs: &[(&Storage, &Layout)],
        outputs: &mut [(&mut Storage, &Layout)],
        _stream: &Stream,
    ) -> Result<()> {
        self.train_op_impl(op, inputs, outputs, _stream)
    }
    fn silu_and_mul(
        &self,
        gate: (&Storage, &Layout),
        up: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        self.silu_and_mul_impl(gate, up, out, _stream)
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
        self.nvfp4_quantize_act_impl(x, packed_out, scales_out, m, k, _stream)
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
        self.silu_mul_quant_nvfp4_impl(x, packed_out, scales_out, m, k, inv_pre, stream)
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
        self.gelu_tanh_mul_quant_nvfp4_impl(x, packed_out, scales_out, m, k, inv_pre, stream)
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
        self.rms_mod_quant_nvfp4_impl(x, scale, shift, y, packed_out, scales_out, m, k, eps, kind, mod_div, _stream)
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
        self.rms_segmod_quant_impl(x, scale, shift, ridx, packed_out, scales_out, m, k, table_rows, eps, mxfp8, _stream)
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
        self.gate_residual_seg_impl(x, y, g, ridx, out, m, d, table_rows, _stream)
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
        self.silu_mul_quant_mxfp8_impl(x, packed_out, scales_out, m, f, _stream)
    }
    fn rms_w_scale_quant_mxfp8(
        &self,
        x: (&Storage, &Layout),
        w: (&Storage, &Layout),
        scale: (&Storage, &Layout),
        packed_out: &mut Storage,
        scales_out: &mut Storage,
        m: usize,
        d: usize,
        eps: f32,
        _stream: &Stream,
    ) -> Result<()> {
        self.rms_w_scale_quant_mxfp8_impl(x, w, scale, packed_out, scales_out, m, d, eps, _stream)
    }
    fn rms_gate_res_rms_mod_quant_mxfp8(
        &self,
        x: (&Storage, &Layout),
        o: (&Storage, &Layout),
        w_o: (&Storage, &Layout),
        gate_raw: (&Storage, &Layout),
        x_out: &mut Storage,
        next: Option<((&Storage, &Layout), (&Storage, &Layout), &mut Storage, &mut Storage)>,
        m: usize,
        d: usize,
        eps: f32,
        _stream: &Stream,
    ) -> Result<()> {
        self.rms_gate_res_rms_mod_quant_mxfp8_impl(x, o, w_o, gate_raw, x_out, next, m, d, eps, _stream)
    }
    fn qkv_qk_norm_rope_inplace(
        &self,
        qkv: (&mut Storage, &Layout),
        norm_q: (&Storage, &Layout),
        norm_k: (&Storage, &Layout),
        cos: (&Storage, &Layout),
        sin: (&Storage, &Layout),
        s: usize,
        h: usize,
        d: usize,
        eps: f32,
        _stream: &Stream,
    ) -> Result<()> {
        self.qkv_qk_norm_rope_inplace_impl(qkv, norm_q, norm_k, cos, sin, s, h, d, eps, _stream)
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
        self.nvfp4_prescale_quant_impl(x, packed_out, scales_out, scale_out, m, k, target, _stream)
    }
    fn silu_mul_nvfp4_prescale_quant(
        &self,
        gate: (&Storage, &Layout),
        up: (&Storage, &Layout),
        packed_out: &mut Storage,
        scales_out: &mut Storage,
        scale_out: &mut Storage,
        m: usize,
        k: usize,
        target: f32,
        _stream: &Stream,
    ) -> Result<()> {
        self.silu_mul_nvfp4_prescale_quant_impl(gate, up, packed_out, scales_out, scale_out, m, k, target, _stream)
    }
    fn layer_norm_plain(&self, x: (&Storage, &Layout), out: &mut Storage, rows: usize, n: usize, eps: f32, _stream: &Stream) -> Result<()> {
        self.layer_norm_plain_impl(x, out, rows, n, eps, _stream)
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
        self.qk_norm_rope_impl(x, w, cos, sin, table_rows, out, rows, heads, d, rot_dim, pos_off, eps, interleaved, _stream)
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
        self.rms_mod_quant_mxfp8_impl(x, scale, shift, y, packed_out, scales_out, m, k, eps, kind, mod_div, _stream)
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
        self.mxfp8_quantize_act_impl(x, packed_out, scales_out, m, k, _stream)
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
        self.linear_quant_prequant_impl(packed_x, scales_x, None, w, out, m, _stream)
    }
    fn linear_quant_prequant_scaled(
        &self,
        packed_x: &Storage,
        scales_x: &Storage,
        row_scale: Option<&Storage>,
        w: &QuantWeight,
        out: (&mut Storage, &Layout),
        m: usize,
        _stream: &Stream,
    ) -> Result<()> {
        self.linear_quant_prequant_impl(packed_x, scales_x, row_scale, w, out, m, _stream)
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
        self.rms_norm_impl(x, w, out, eps, qwen_gain, _stream)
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
        self.rms_norm_residual_impl(x, residual, w, hidden_out, y, eps, qwen_gain, _stream)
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
        self.layer_norm_impl(x, w, bias, out, eps, _stream)
    }
    fn rope_split(
        &self,
        x: (&Storage, &Layout),
        cos: (&Storage, &Layout),
        sin: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        self.rope_split_impl(x, cos, sin, out, _stream)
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
        self.rope_split_partial_impl(x, cos, sin, rot_dim, out, _stream)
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
        self.rope_interleaved_impl(x, cos, sin, h, out, _stream)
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
        self.flash_attention_impl(q, k, v, out, scale, causal, _stream)
    }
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
        self.group_rms_impl(x, w, out, rows, groups, group, eps, _stream)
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
        self.hc_mix_impl(up, normed, out, rows, hc, h, _stream)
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
        self.hc_inject_impl(hyper, block, w, out, rows, hc, h, _stream)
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
        self.scale_act_impl(x, out, n, scale, act, _stream)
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
        self.weighted_rows_sum_impl(parts, w, out, t, kk, h, _stream)
    }
    fn attention_wide(&self, q: (&Storage, &Layout), k: (&Storage, &Layout), v: (&Storage, &Layout), out: &mut Storage, bn: (usize, usize), scale: f32, _stream: &Stream) -> Result<()> {
        let (ctx, stream) = ctx_stream_of(q.0, "attention_wide")?;
        let kern = crate::ops::attention::wide::AttnWideKernels::for_context(&ctx)?;
        crate::ops::attention::wide::attn_wide_bf16(
            &kern,
            &stream,
            dptr(q.0, q.1.byte_offset(), "attention_wide: q")?,
            dptr(k.0, k.1.byte_offset(), "attention_wide: k")?,
            dptr(v.0, v.1.byte_offset(), "attention_wide: v")?,
            dptr(out, 0, "attention_wide: out")?,
            bn.0 as u32,
            bn.1 as u32,
            scale,
        )
    }
    fn nabla_select(&self, p: (&Storage, &Layout), list: &mut Storage, count: &mut Storage, h: usize, nb: usize, grid: (usize, usize, usize), win: (usize, usize, usize), thr: f32, _stream: &Stream) -> Result<()> {
        let (ctx, stream) = ctx_stream_of(p.0, "nabla_select")?;
        let k = crate::ops::attention::nabla::NablaKernels::for_context(&ctx)?;
        crate::ops::attention::nabla::nabla_select(
            &k,
            &stream,
            dptr(p.0, p.1.byte_offset(), "nabla_select: p")?,
            dptr(list, 0, "nabla_select: list")?,
            dptr(count, 0, "nabla_select: count")?,
            h as u32,
            nb as u32,
            (grid.0 as u32, grid.1 as u32, grid.2 as u32),
            (win.0 as u32, win.1 as u32, win.2 as u32),
            thr,
        )
    }
    fn attention_nabla(&self, q: (&Storage, &Layout), k: (&Storage, &Layout), v: (&Storage, &Layout), list: (&Storage, &Layout), count: (&Storage, &Layout), out: &mut Storage, h: usize, nb: usize, scale: f32, _stream: &Stream) -> Result<()> {
        let (ctx, stream) = ctx_stream_of(q.0, "attention_nabla")?;
        let kern = crate::ops::attention::nabla::NablaKernels::for_context(&ctx)?;
        crate::ops::attention::nabla::attn_nabla(
            &kern,
            &stream,
            dptr(q.0, q.1.byte_offset(), "attention_nabla: q")?,
            dptr(k.0, k.1.byte_offset(), "attention_nabla: k")?,
            dptr(v.0, v.1.byte_offset(), "attention_nabla: v")?,
            dptr(out, 0, "attention_nabla: out")?,
            dptr(list.0, list.1.byte_offset(), "attention_nabla: list")?,
            dptr(count.0, count.1.byte_offset(), "attention_nabla: count")?,
            h as u32,
            nb as u32,
            scale,
        )
    }
    fn chan_rms_mod(&self, x: (&Storage, &Layout), gamma: (&Storage, &Layout), y: Option<(&Storage, &Layout)>, b: Option<(&Storage, &Layout)>, tmap: Option<(&Storage, &Layout)>, out: &mut Storage, dims: [usize; 9], scale: f32, silu: bool, channels_last: bool, _stream: &Stream) -> Result<()> {
        let (ctx, stream) = ctx_stream_of(x.0, "chan_rms_mod")?;
        let k = crate::ops::norm::chan_mod::ChanModKernels::for_context(&ctx)?;
        let opt = |t: Option<(&Storage, &Layout)>, w: &str| -> Result<u64> { match t { Some((s, l)) => dptr(s, l.byte_offset(), w), None => Ok(0) } };
        let ptrs = [
            dptr(x.0, x.1.byte_offset(), "chan_rms_mod: x")?,
            dptr(gamma.0, gamma.1.byte_offset(), "chan_rms_mod: gamma")?,
            opt(y, "chan_rms_mod: y")?,
            opt(b, "chan_rms_mod: b")?,
            opt(tmap, "chan_rms_mod: tmap")?,
            dptr(out, 0, "chan_rms_mod: out")?,
        ];
        let d = dims.map(|v| v as i32);
        crate::ops::norm::chan_mod::chan_mod(&k, &stream, x.1.dtype(), ptrs, d, scale, silu, channels_last)
    }
    fn attention_relpos(
        &self,
        q: (&Storage, &Layout),
        k: (&Storage, &Layout),
        v: (&Storage, &Layout),
        rel_h: (&Storage, &Layout),
        rel_w: (&Storage, &Layout),
        out: &mut Storage,
        dtype: DType,
        gns: (usize, usize, usize),
        scale: f32,
        _stream: &Stream,
    ) -> Result<()> {
        if dtype != DType::BF16 {
            return Err(SynaptixError::Unsupported("attention_relpos: только BF16"));
        }
        let (ctx, stream) = ctx_stream_of(q.0, "attention_relpos")?;
        let kern = crate::ops::attention::relpos::AttnRelposKernels::for_context(&ctx)?;
        crate::ops::attention::relpos::attn_relpos_bf16(
            &kern,
            &stream,
            dptr(q.0, q.1.byte_offset(), "attention_relpos: q")?,
            dptr(k.0, k.1.byte_offset(), "attention_relpos: k")?,
            dptr(v.0, v.1.byte_offset(), "attention_relpos: v")?,
            dptr(rel_h.0, rel_h.1.byte_offset(), "attention_relpos: rel_h")?,
            dptr(rel_w.0, rel_w.1.byte_offset(), "attention_relpos: rel_w")?,
            dptr(out, 0, "attention_relpos: out")?,
            gns.0 as u32,
            gns.1 as u32,
            gns.2 as u32,
            scale,
        )
    }
    fn dit_mod(
        &self,
        x: (&Storage, &Layout),
        y: Option<(&Storage, &Layout)>,
        vecs: [Option<(&Storage, &Layout)>; 4],
        xout: Option<&mut Storage>,
        nout: Option<&mut Storage>,
        rows: usize,
        d: usize,
        eps: f32,
        _stream: &Stream,
    ) -> Result<()> {
        let (st, lo) = x;
        let (ctx, stream) = ctx_stream_of(st, "dit_mod")?;
        let k = crate::ops::norm::dit_mod::DitModKernels::for_context(&ctx)?;
        let ptr = |s: &Storage, l: &Layout, what: &str| dptr(s, l.byte_offset(), what);
        let mut p = [0u64; 8];
        p[0] = ptr(st, lo, "dit_mod: x")?;
        if let Some((s, l)) = y {
            p[1] = ptr(s, l, "dit_mod: y")?;
        }
        for (i, v) in vecs.iter().enumerate() {
            if let Some((s, l)) = v {
                p[2 + i] = ptr(s, l, "dit_mod: vec")?;
            }
        }
        if let Some(s) = xout {
            p[6] = dptr(s, 0, "dit_mod: xout")?;
        }
        if let Some(s) = nout {
            p[7] = dptr(s, 0, "dit_mod: nout")?;
        }
        crate::ops::norm::dit_mod::dit_mod(&k, &stream, lo.dtype(), p, rows as u32, d as u32, eps)
    }
    fn argmax_rows(&self, src: (&Storage, &Layout), out: (&mut Storage, &Layout), _stream: &Stream) -> Result<()> {
        let (st, lo) = src;
        if lo.dims().len() != 2 || !lo.is_contiguous() {
            return Err(SynaptixError::Unsupported("argmax_rows: ждём contiguous [rows, cols]"));
        }
        let (rows, cols) = (lo.dims()[0], lo.dims()[1]);
        let esz = lo.dtype().size_in_bits() / 8;
        let (ctx, stream) = ctx_stream_of(st, "argmax_rows")?;
        let k = crate::ops::reduction::argmax::ArgmaxRowsKernels::for_context(&ctx)?;
        crate::ops::reduction::argmax::argmax_rows(
            &k,
            &stream,
            lo.dtype(),
            dptr(st, lo.offset() * esz, "argmax_rows: src")?,
            dptr(out.0, out.1.byte_offset(), "argmax_rows: out")?,
            rows as u32,
            cols as u32,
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
        self.topk_rows_impl(scores, indices, values, k, _stream)
    }
    fn topk_wide(
        &self,
        scores: (&Storage, &Layout),
        valid: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        k: usize,
        _stream: &Stream,
    ) -> Result<()> {
        self.topk_wide_impl(scores, valid, out, k, _stream)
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
        self.flash_attention_blocks_impl(q, k, v, table, tail_from, tail_len, out, ratio, scale, row_offset, _stream)
    }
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
        self.flash_attention_blocks_mxfp8_impl(q, k, v, k_scale, v_scale, table, tail_from, tail_len, out, ratio, scale, row_offset, _stream)
    }
    fn mxfp8_dequant(
        &self,
        packed: (&Storage, &Layout),
        scales: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        self.mxfp8_dequant_impl(packed, scales, out, _stream)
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
        self.block_dequant_impl(packed, dtype, out, n, k, _stream)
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
        self.block_gather_dequant_impl(table, dtype, ids, out, vocab, k, _stream)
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
        self.quant_gemv_batched_impl(w_packed, w_scales, dtype, x, x_rows, out, n, k, _stream)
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
        self.flash_attention_window_impl(q, k, v, out, scale, window, causal, _stream)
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
        self.flash_attention_bshd_impl(q, k, v, out, scale, causal, _stream)
    }
    fn flash_attention_varlen_bshd(
        &self,
        q: (&Storage, &Layout),
        k: (&Storage, &Layout),
        v: (&Storage, &Layout),
        tile_meta: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        scale: f32,
        _stream: &Stream,
    ) -> Result<()> {
        self.flash_attention_varlen_bshd_impl(q, k, v, tile_meta, out, scale, _stream)
    }
    fn randn_seeded(
        &self,
        out: (&mut Storage, &Layout),
        seed: u64,
        _stream: &Stream,
    ) -> Result<()> {
        self.randn_seeded_impl(out, seed, _stream)
    }
    fn kv_append(
        &self,
        dst: (&mut Storage, &Layout),
        src: (&Storage, &Layout),
        seq_pos: usize,
        _stream: &Stream,
    ) -> Result<()> {
        self.kv_append_impl(dst, src, seq_pos, _stream)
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
        self.rope_apply_dev_impl(x, cos, sin, start_pos, out, rotary_dim, _stream)
    }
    fn kv_append_dev(
        &self,
        dst: (&mut Storage, &Layout),
        src: (&Storage, &Layout),
        seq_pos: (&Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        self.kv_append_dev_impl(dst, src, seq_pos, _stream)
    }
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
        self.flash_attention_window_dev_impl(q, k, v, t_cache, out, scale, window, causal, _stream)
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
        self.flash_attention_dev_impl(q, k, v, t_cache, out, scale, causal, _stream)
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
        self.flash_attention_prefill_dev_impl(q, k, v, t_cache, out, scale, causal, _stream)
    }
    fn kv_append_quant_mxfp8_dev(
        &self,
        dst: (&mut Storage, &Layout),
        scale_dst: (&mut Storage, &Layout),
        src: (&Storage, &Layout),
        seq_pos: (&Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        self.kv_append_quant_mxfp8_dev_impl(dst, scale_dst, src, seq_pos, _stream)
    }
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
        self.flash_attention_mxfp8kv_dev_impl(q, k, v, k_scale, v_scale, t_cache, out, scale, causal, _stream)
    }
    fn kv_append_quant_nvfp4_dev(
        &self,
        dst: (&mut Storage, &Layout),
        scale_dst: (&mut Storage, &Layout),
        src: (&Storage, &Layout),
        seq_pos: (&Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        self.kv_append_quant_nvfp4_dev_impl(dst, scale_dst, src, seq_pos, _stream)
    }
    fn flash_attention_nvfp4kv_dev(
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
        self.flash_attention_nvfp4kv_dev_impl(q, k, v, k_scale, v_scale, t_cache, out, scale, causal, _stream)
    }
    fn embed_gather(
        &self,
        table: (&Storage, &Layout),
        ids: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        self.embed_gather_impl(table, ids, out, _stream)
    }
    fn nvfp4_repack(
        &self,
        packed: &Storage,
        out: &mut Storage,
        n: usize,
        k: usize,
        _stream: &Stream,
    ) -> Result<()> {
        self.nvfp4_repack_impl(packed, out, n, k, _stream)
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
        self.moe_combine_impl(y, inv, w, out, t, k, d, _stream)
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
        self.nvfp4_gemm_grouped_impl(w_shuf, w_scales, x_packed, x_scales, row_off, rows, out, n, k, _stream)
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
        self.nvfp4_gemv_batched_impl(w_shuf, w_scales, x_packed, x_scales, x_rows, out, n, k, _stream)
    }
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
        self.quant_gemm_grouped_impl(w_table, s_table, dtype, segments, x, x_len, x_rows, out, n, k, experts, prefer_fp8, _stream)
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
        self.quant_gemv_indexed_impl(w_table, s_table, dtype, idx, x, out, n, k, experts, pairs, rows_per_pair, _stream)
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
        self.nvfp4_gemv_indexed_impl(w_table, s_table, idx, x_packed, x_scales, out, n, k, experts, pairs, rows_per_pair, _stream)
    }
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
        self.dec_attn_tail_impl(dtype, attn_out, post_w, hidden_in, hidden_out, outs, h, eps_post, eps, _stream)
    }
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
        self.dec_ffn_tail_impl(dtype, dense_out, moe_acc, gate_logit, hidden_in, w_post_dense, w_post_moe, w_post_mlp, layer_scalar, hidden_out, next_w, next_bf16, next_mx, h, eps_post, eps, _stream)
    }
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
        self.dec_geglu_quant_nvfp4_impl(gate, up, stride, dtype, silu, packed, scales, rows, inter, topk, _stream)
    }
    fn dec_silu_mul_quant_nvfp4_prescale(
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
        self.dec_silu_mul_quant_nvfp4_prescale_impl(gu, dtype, packed, scales, row_scale, rows, inter, target, _stream)
    }
    fn logit_scale_softcap(
        &self,
        dtype: DType,
        x: &Storage,
        y: &mut Storage,
        n: usize,
        scale: f32,
        cap: f32,
        _stream: &Stream,
    ) -> Result<()> {
        self.logit_scale_softcap_impl(dtype, x, y, n, scale, cap, _stream)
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
        self.dec_geglu_impl(gate, up, stride, dtype, silu, out, rows, inter, topk, _stream)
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
        self.dec_router_logits_impl(dtype, w, x, out, e, h, _stream)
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
        self.quant_gemv_grouped_impl(groups, dtype, k, x, out, _stream)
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
        self.quant_gemv_indexed_acc_impl(w_table, s_table, dtype, idx, pw, x, acc, n, k, experts, pairs, rows_per_pair, _stream)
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
        self.quant_gemv_indexed_swiglu_impl(w_table, s_table, dtype, idx, x, out, inter, k, experts, pairs, rows_per_pair, _stream)
    }

    fn quant_gemv_indexed_relu2c(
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
        self.quant_gemv_indexed_relu2c_impl(w_table, s_table, dtype, idx, x, out, n, k, experts, pairs, rows_per_pair, lim, _stream)
    }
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
        kv_fmt: u8,
        max_seq: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        q_stride: usize,
        eps: f32,
        _stream: &Stream,
    ) -> Result<()> {
        self.dec_attn_prep_impl(dtype, q, k, v, q_norm, k_norm, v_norm, cos, sin, pos, rotary_dim, kv_pos, q_out, k_cache, v_cache, kv_scales, kv_fmt, max_seq, nh, nkv, hd, q_stride, eps, _stream)
    }
    fn dec_gemv_grouped(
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
        self.dec_gemv_grouped_impl(groups, x_packed, x_scales, row_scale, out, out_dtype, router, _stream)
    }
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
        self.dec_gemv_indexed_impl(w_table, s_table, idx, x_packed, x_scales, rows_per_pair, out, n, k, experts, pairs, _stream)
    }
    fn dec_flash_gqa(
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
        self.dec_flash_gqa_impl(dtype, q, k, v, kv_scales, kv_fmt, tkv, scale, window, cap, nh, nkv, hd, splits, parts, gate, out, out_mx, _stream)
    }
    fn dec_flash_gqa_supported(&self, hd: usize, nrep: usize, kv_fmt: u8) -> bool {
        self.dec_flash_gqa_supported_impl(hd, nrep, kv_fmt)
    }
    fn embed_gather_nvfp4(
        &self,
        table: &Storage,
        scales: &Storage,
        ids: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        vocab: usize,
        dim: usize,
        global: f32,
        shuffled: bool,
        _stream: &Stream,
    ) -> Result<()> {
        self.embed_gather_nvfp4_impl(table, scales, ids, out, vocab, dim, global, shuffled)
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
        self.embed_gather_mxfp8_impl(table, scales, ids, out, vocab, dim, _stream)
    }
    fn kv_append_quant_mxfp8(
        &self,
        dst: (&mut Storage, &Layout),
        scale_dst: (&mut Storage, &Layout),
        src: (&Storage, &Layout),
        seq_pos: usize,
        _stream: &Stream,
    ) -> Result<()> {
        self.kv_append_quant_mxfp8_impl(dst, scale_dst, src, seq_pos, _stream)
    }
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
        self.flash_attention_mxfp8kv_impl(q, k, v, k_scale, v_scale, out, scale, causal, _stream)
    }
    fn kv_append_quant_nvfp4(
        &self,
        dst: (&mut Storage, &Layout),
        scale_dst: (&mut Storage, &Layout),
        src: (&Storage, &Layout),
        seq_pos: usize,
        _stream: &Stream,
    ) -> Result<()> {
        self.kv_append_quant_nvfp4_impl(dst, scale_dst, src, seq_pos, _stream)
    }
    fn flash_attention_nvfp4kv(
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
        self.flash_attention_nvfp4kv_impl(q, k, v, k_scale, v_scale, out, scale, causal, _stream)
    }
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
        self.linear_attn_decode_step_impl(qkv, conv_w, a, b, dt_bias, a_log, z, norm_w, conv_state, ssm_state, out, num_k, num_v, dk, dv, conv_kernel, q_scale, eps, gate_sigmoid, _stream)
    }
    fn linear_attn_verify_steps(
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
        self.linear_attn_verify_steps_impl(all_in, conv_w, dt_bias, a_log, norm_w, conv_state, ssm_state, snap_conv, snap_ssm, out, s_steps, num_k, num_v, dk, dv, conv_kernel, q_scale, eps, gate_sigmoid, _stream)
    }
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
        self.linear_attn_chunk_prefill_impl(qkv, conv_w, a, b, dt_bias, a_log, conv_state, ssm_state, out, num_k, num_v, hk, hv, conv_kernel, t_in, t_pad, chunk_size, q_scale, silu, _stream)
    }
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
        self.gated_delta_rule_prefill_impl(q, k, v, g, beta, ssm_state, out, q_scale, bh, t, hk, hv, cs, _stream)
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
        self.conv2d_impl(input, weight, bias, out, stride, padding, _stream)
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
        self.conv3d_impl(input, weight, bias, out, stride, padding, _stream)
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
        self.im2col_impl(input, col, kh, kw, h_out, w_out, stride, padding, m_offset, m_count, _stream)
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
        self.group_norm_impl(x, weight, bias, out, num_groups, eps, silu, nhwc, _stream)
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
        self.pixel_norm_impl(x, out, c, eps, silu, _stream)
    }
    fn nchw_to_nhwc(
        &self,
        src: (&Storage, &Layout),
        dst: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        self.nchw_to_nhwc_impl(src, dst, _stream)
    }
    fn nhwc_to_nchw(
        &self,
        src: (&Storage, &Layout),
        dst: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        self.nhwc_to_nchw_impl(src, dst, _stream)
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
        self.conv2d_implicit_nhwc_impl(input_nhwc, filter_krsc, bias, residual, temb, out, out_nhwc, stride, padding, _stream)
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
        self.conv_epilogue_impl(out2d, bias, residual, temb_bc, out, b, c, h, w, _stream)
    }
    fn geglu_split(
        &self,
        inp: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        self.geglu_split_impl(inp, out, _stream)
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
        self.snake_impl(x, a, binv, out, c, t_len, _stream)
    }
    fn upsample_nearest2x(
        &self,
        input: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        self.upsample_nearest2x_impl(input, out, _stream)
    }
    fn upsample_nearest2x_nhwc(
        &self,
        input: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        self.upsample_nearest2x_nhwc_impl(input, out, _stream)
    }
    fn upsample_nearest2d(
        &self,
        input: (&Storage, &Layout),
        out: (&mut Storage, &Layout),
        stride: (usize, usize),
        _stream: &Stream,
    ) -> Result<()> {
        self.upsample_nearest2d_impl(input, out, stride, _stream)
    }
    fn pixel_shuffle_crop_bias(
        &self,
        input: (&Storage, &Layout),
        bias: Option<(&Storage, &Layout)>,
        out: (&mut Storage, &Layout),
        stride: (usize, usize),
        pad: (usize, usize),
        _stream: &Stream,
    ) -> Result<()> {
        self.pixel_shuffle_crop_bias_impl(input, bias, out, stride, pad, _stream)
    }
    fn dflash_block_conv(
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
        self.dflash_block_conv_impl(x, delta, base, out, bs, h, taps, groups, group, side, _stream)
    }
    fn linear_quant_w4a16_grouped(
        &self,
        x: (&Storage, &Layout),
        weights: &[&QuantWeight],
        outs: &mut [(&mut Storage, &Layout)],
        _stream: &Stream,
    ) -> Result<()> {
        self.linear_quant_w4a16_grouped_impl(x, weights, outs, _stream)
    }
    fn reduce(
        &self,
        op: ReduceOp,
        src: (&Storage, &Layout),
        dst: (&mut Storage, &Layout),
        dims: &[usize],
        _stream: &Stream,
    ) -> Result<()> {
        self.reduce_impl(op, src, dst, dims, _stream)
    }
}

pub(super) fn fp8_attention_applies(dtype: DType, d: usize, causal: bool, h: usize, hkv: usize, s_q: usize, s_kv: usize) -> bool {
    synaptix_core::precision::attention_fp8() && matches!(dtype, DType::BF16 | DType::F16) && d == 128 && !causal && h == hkv && s_q >= 256 && s_kv >= 256
}

pub(super) fn mxfp8_gemv_a16_on() -> bool {
    true
}

pub(super) fn small_m_gemv_rows() -> usize {
    4
}
