use std::sync::{Arc, OnceLock};

use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use parking_lot::Mutex;
use synaptix_core::error::{Result, SynaptixError};

use crate::runtime::compile::{compile_module, load_fn};

pub struct DeltaRuleKernels {
    _module: Arc<CudaModule>,
    step: CudaFunction,
}

static CACHE: OnceLock<Mutex<Vec<(usize, Arc<DeltaRuleKernels>)>>> = OnceLock::new();

impl DeltaRuleKernels {
    pub fn for_context(ctx: &Arc<CudaContext>) -> Result<Arc<Self>> {
        let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
        let key = Arc::as_ptr(ctx) as usize;
        {
            let g = cache.lock();
            for (k, v) in g.iter() {
                if *k == key {
                    return Ok(v.clone());
                }
            }
        }
        let src = include_str!("delta_rule.cu");
        let module = compile_module(ctx, src, "delta_rule.cu")?;
        let new = Arc::new(Self {
            step: load_fn(&module, "delta_rule_step_f32")?,
            _module: module,
        });
        cache.lock().push((key, new.clone()));
        Ok(new)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn delta_rule_step(
        &self,
        stream: &Arc<CudaStream>,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        state: &mut CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        b: u32,
        h: u32,
        hk: u32,
        hv: u32,
    ) -> Result<()> {
        let shared_bytes = ((hk + 2) as usize * std::mem::size_of::<f32>()) as u32;
        let cfg = LaunchConfig {
            grid_dim: (b, h, 1),
            block_dim: (hk, 1, 1),
            shared_mem_bytes: shared_bytes,
        };
        let mut builder = stream.launch_builder(&self.step);
        builder
            .arg(q)
            .arg(k)
            .arg(v)
            .arg(beta)
            .arg(state)
            .arg(out)
            .arg(&b)
            .arg(&h)
            .arg(&hk)
            .arg(&hv);
        unsafe {
            builder
                .launch(cfg)
                .map_err(|e| SynaptixError::Cuda(format!("launch delta_rule_step: {e:?}")))?;
        }
        Ok(())
    }
}
