use std::sync::{Arc, OnceLock};

use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, CudaView, LaunchConfig, PushKernelArg};
use parking_lot::Mutex;
use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};

use crate::runtime::compile::{compile_module, load_fn};

pub struct Mxfp6QuantKernels {
    _module: Arc<CudaModule>,
    q_f16: CudaFunction,
    q_bf16: CudaFunction,
    dq_f16: CudaFunction,
    dq_bf16: CudaFunction,
}

static CACHE: OnceLock<Mutex<Vec<(usize, Arc<Mxfp6QuantKernels>)>>> = OnceLock::new();

impl Mxfp6QuantKernels {
    pub fn for_context(ctx: &Arc<CudaContext>) -> Result<Arc<Self>> {
        let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
        let key = Arc::as_ptr(ctx) as usize;
        if let Some((_, k)) = cache.lock().iter().find(|(p, _)| *p == key) {
            return Ok(k.clone());
        }
        let module = compile_module(ctx, include_str!("mxfp6_quant.cu"), "mxfp6_quant.cu")?;
        let q_f16 = load_fn(&module, "quantize_f16_to_mxfp6")?;
        let q_bf16 = load_fn(&module, "quantize_bf16_to_mxfp6")?;
        let dq_f16 = load_fn(&module, "mxfp6_dequant_f16")?;
        let dq_bf16 = load_fn(&module, "mxfp6_dequant_bf16")?;
        let new = Arc::new(Self {
            _module: module,
            q_f16,
            q_bf16,
            dq_f16,
            dq_bf16,
        });
        cache.lock().push((key, new.clone()));
        Ok(new)
    }

    pub fn quantize(
        &self,
        stream: &Arc<CudaStream>,
        src: &CudaView<'_, u8>,
        packed: &mut CudaSlice<u8>,
        scales: &mut CudaSlice<u8>,
        n_blocks: u32,
        dtype: DType,
    ) -> Result<()> {
        if n_blocks == 0 {
            return Ok(());
        }
        let f = match dtype {
            DType::F16 => &self.q_f16,
            DType::BF16 => &self.q_bf16,
            _ => return Err(SynaptixError::Unsupported("quantize_mxfp6: dtype (F16/BF16)")),
        };
        let warps_per_block = 8u32;
        let cfg = LaunchConfig {
            grid_dim: (n_blocks.div_ceil(warps_per_block), 1, 1),
            block_dim: (warps_per_block * 32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut b = stream.launch_builder(f);
        b.arg(src);
        b.arg(packed);
        b.arg(scales);
        b.arg(&n_blocks);
        unsafe { b.launch(cfg) }.map_err(|e| SynaptixError::Cuda(format!("quantize_mxfp6: {e:?}")))?;
        Ok(())
    }

    pub fn dequantize(
        &self,
        stream: &Arc<CudaStream>,
        packed: &CudaView<'_, u8>,
        scales: &CudaView<'_, u8>,
        dst: &mut CudaSlice<u8>,
        n_blocks: u32,
        out_dtype: DType,
    ) -> Result<()> {
        if n_blocks == 0 {
            return Ok(());
        }
        let f = match out_dtype {
            DType::F16 => &self.dq_f16,
            DType::BF16 => &self.dq_bf16,
            _ => return Err(SynaptixError::Unsupported("mxfp6_dequant: dtype (F16/BF16)")),
        };
        let warps_per_block = 8u32;
        let cfg = LaunchConfig {
            grid_dim: (n_blocks.div_ceil(warps_per_block), 1, 1),
            block_dim: (warps_per_block * 32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut b = stream.launch_builder(f);
        b.arg(packed);
        b.arg(scales);
        b.arg(dst);
        b.arg(&n_blocks);
        unsafe { b.launch(cfg) }.map_err(|e| SynaptixError::Cuda(format!("mxfp6_dequant: {e:?}")))?;
        Ok(())
    }
}
