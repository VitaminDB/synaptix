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
    "ling32_conv1d_silu",
    "ling32_conv1d_silu_prefill",
    "ling32_conv1d_state_put",
    "ling32_kda_step",
    "ling32_kda_chunk_prep",
    "ling32_kda_chunk_wy",
    "ling32_kda_chunk_state",
    "ling32_rmsnorm_gated_sigmoid",
    "ling32_mla_rope_interleave",
    "ling32_mla_mrope_interleave",
    "ling32_splice_rows_bf16",
    "ling32_mla_kv_put",
    "ling32_mla_prefill",
    "ling32_mla_splitk",
    "ling32_mla_reduce",
    "ling32_mla_head_gate",
    "ling32_mla_bmm_bf16",
    "ling32_router_group_topk",
    "ling32_swiglu_alpha_limit",
    "ling32_swiglu_pair_limit",
    "ling32_weighted_sum_alpha",
    "ling32_scatter_add_bf16_w",
];

const SRC: &str = concat!(
    include_str!("../hy4/common.cuh"),
    "\n",
    include_str!("ling32_ops.cu"),
    "\n",
    include_str!("ling32_kda.cu"),
    "\n",
    include_str!("ling32_mla.cu"),
);

pub struct Ling32Kernels {
    _module: Arc<CudaModule>,
    fns: HashMap<&'static str, CudaFunction>,
}

static CACHE: OnceLock<Mutex<Vec<(usize, Arc<Ling32Kernels>)>>> = OnceLock::new();

impl Ling32Kernels {
    pub fn for_context(ctx: &Arc<CudaContext>) -> Result<Arc<Self>> {
        let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
        let key = Arc::as_ptr(ctx) as usize;
        if let Some((_, v)) = cache.lock().iter().find(|(k, _)| *k == key) {
            return Ok(v.clone());
        }
        let module = compile_module(ctx, SRC, "ling32.cu")?;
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
            .ok_or_else(|| SynaptixError::Cuda(format!("ling32: missing kernel {kernel}")))?;
        let arg = Arg(*a);
        let mut b = stream.launch_builder(f);
        b.arg(&arg);
        let cfg = LaunchConfig { grid_dim: grid, block_dim: (block, 1, 1), shared_mem_bytes: 0 };
        unsafe { b.launch(cfg) }.map_err(|e| SynaptixError::Cuda(format!("launch {kernel}: {e:?}")))?;
        Ok(())
    }
}
