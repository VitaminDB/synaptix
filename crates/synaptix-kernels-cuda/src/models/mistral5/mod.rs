pub use crate::ops::gemm;
pub use crate::ops::moe;
pub use crate::ops::norm::rms;
pub use crate::ops::quant;

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaStream, LaunchConfig, PushKernelArg};
use parking_lot::Mutex;
use synaptix_core::error::{Result, SynaptixError};

use crate::runtime::compile::{compile_module, load_fn};

const NAMES: &[&str] = &[
    "mistral5_wide_read",
    "mistral5_wide_read2",
    "mistral5_wide_write",
    "mistral5_wide_write_read",
    "mistral5_wide_write_read2",
    "mistral5_wide_init",
    "mistral5_conv_silu",
    "mistral5_gdp_scan",
    "mistral5_gdp_scan_gate_norm",
    "mistral5_gdp_expand",
    "mistral5_gdp_gather",
    "mistral5_gate_norm",
    "mistral5_moe_reduce_norm",
    "mistral5_cache_put",
    "mistral5_cache_put_kv",
    "mistral5_relu2c",
    "mistral5_layernorm",
    "mistral5_idx_score",
    "mistral5_mqa_decode",
    "mistral5_sparse_attn",
];

const SRC: &str = concat!(include_str!("../hy4/common.cuh"), "\n", include_str!("mistral5.cu"));

pub struct Mistral5Kernels {
    _module: Arc<CudaModule>,
    fns: HashMap<&'static str, CudaFunction>,
}

static CACHE: OnceLock<Mutex<Vec<(usize, Arc<Mistral5Kernels>)>>> = OnceLock::new();

impl Mistral5Kernels {
    pub fn for_context(ctx: &Arc<CudaContext>) -> Result<Arc<Self>> {
        let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
        let key = Arc::as_ptr(ctx) as usize;
        if let Some((_, v)) = cache.lock().iter().find(|(k, _)| *k == key) {
            return Ok(v.clone());
        }
        let module = compile_module(ctx, SRC, "mistral5.cu")?;
        let mut fns = HashMap::new();
        for n in NAMES {
            fns.insert(*n, load_fn(&module, n)?);
        }
        let new = Arc::new(Self { _module: module, fns });
        cache.lock().push((key, new.clone()));
        Ok(new)
    }

    pub fn launch(
        &self,
        stream: &Arc<CudaStream>,
        kernel: &str,
        a: &synaptix_core::backend::Ink2Launch,
        grid: (u32, u32, u32),
        block: u32,
    ) -> Result<()> {
        #[repr(transparent)]
        struct Arg(synaptix_core::backend::Ink2Launch);
        unsafe impl cudarc::driver::DeviceRepr for Arg {}
        let f = self
            .fns
            .get(kernel)
            .ok_or_else(|| SynaptixError::Cuda(format!("mistral5: missing kernel {kernel}")))?;
        let arg = Arg(*a);
        let mut b = stream.launch_builder(f);
        b.arg(&arg);
        let cfg = LaunchConfig { grid_dim: grid, block_dim: (block, 1, 1), shared_mem_bytes: 0 };
        unsafe { b.launch(cfg) }.map_err(|e| SynaptixError::Cuda(format!("launch {kernel}: {e:?}")))?;
        Ok(())
    }
}
