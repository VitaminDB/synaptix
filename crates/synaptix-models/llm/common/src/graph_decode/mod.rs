use std::sync::Arc;

use cudarc::driver::CudaGraph;
use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;

use crate::model::ModelError;

pub struct GraphedDecode {
    pub tok_buf: Tensor,
    pub pos_buf: Tensor,
    pub logits_buf: Tensor,
    graph: Option<Arc<CudaGraph>>,
    stamp: (u64, u64),
    warm_steps: usize,
    min_warm_steps: usize,
}

unsafe impl Send for GraphedDecode {}
unsafe impl Sync for GraphedDecode {}

impl GraphedDecode {
    pub fn new(vocab_size: usize, device: Device, min_warm_steps: usize) -> Result<Self, ModelError> {
        let tok_buf = Tensor::zeros(vec![1], DType::U32, device)
            .map_err(|e| ModelError::Forward(e.to_string()))?;
        let pos_buf = Tensor::zeros(vec![1], DType::I32, device)
            .map_err(|e| ModelError::Forward(e.to_string()))?;
        let logits_buf = Tensor::zeros(vec![1, vocab_size], DType::F32, device)
            .map_err(|e| ModelError::Forward(e.to_string()))?;
        Ok(Self {
            tok_buf,
            pos_buf,
            logits_buf,
            graph: None,
            stamp: (0, 0),
            warm_steps: 0,
            min_warm_steps,
        })
    }

    pub fn invalidate(&mut self) {
        self.graph = None;
        self.warm_steps = 0;
    }

    pub fn is_captured(&self) -> bool {
        self.graph.is_some()
    }

    pub fn step_or_capture<F>(
        &mut self,
        device: Device,
        token: u32,
        pos: i32,
        stamp: (u64, u64),
        mut run_body: F,
    ) -> Result<&Tensor, ModelError>
    where
        F: FnMut(&Tensor, &Tensor, &mut Tensor) -> Result<(), ModelError>,
    {
        if crate::ablit::is_active() {
            self.invalidate();
            let t = Tensor::from_slice(&[token], vec![1], device)
                .map_err(|e| ModelError::Forward(e.to_string()))?;
            let p = Tensor::from_slice(&[pos], vec![1], device)
                .map_err(|e| ModelError::Forward(e.to_string()))?;
            self.tok_buf.copy_from(&t).map_err(|e| ModelError::Forward(e.to_string()))?;
            self.pos_buf.copy_from(&p).map_err(|e| ModelError::Forward(e.to_string()))?;
            run_body(&self.tok_buf, &self.pos_buf, &mut self.logits_buf)?;
            return Ok(&self.logits_buf);
        }

        if self.stamp != stamp {
            self.invalidate();
            self.stamp = stamp;
        }

        let t = Tensor::from_slice(&[token], vec![1], device)
            .map_err(|e| ModelError::Forward(e.to_string()))?;
        let p = Tensor::from_slice(&[pos], vec![1], device)
            .map_err(|e| ModelError::Forward(e.to_string()))?;
        self.tok_buf.copy_from(&t).map_err(|e| ModelError::Forward(e.to_string()))?;
        self.pos_buf.copy_from(&p).map_err(|e| ModelError::Forward(e.to_string()))?;

        if let Some(g) = &self.graph {
            g.launch().map_err(|e| ModelError::Forward(format!("graph launch: {e:?}")))?;
            return Ok(&self.logits_buf);
        }

        if self.warm_steps < self.min_warm_steps {
            self.warm_steps += 1;
            run_body(&self.tok_buf, &self.pos_buf, &mut self.logits_buf)?;
            return Ok(&self.logits_buf);
        }

        let Device::Cuda(ord) = device else {
            run_body(&self.tok_buf, &self.pos_buf, &mut self.logits_buf)?;
            return Ok(&self.logits_buf);
        };
        let stream = synaptix_core::device::cuda::default_stream(ord)
            .map_err(|e| ModelError::Forward(e.to_string()))?;
        stream
            .begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
            .map_err(|e| ModelError::Forward(format!("begin_capture: {e:?}")))?;
        let body_res = run_body(&self.tok_buf, &self.pos_buf, &mut self.logits_buf);
        let cap_res = stream.end_capture(
            cudarc::driver::sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        );
        body_res?;
        if let Ok(Some(g)) = cap_res {
            let g = Arc::new(g);
            g.launch().map_err(|e| ModelError::Forward(format!("graph launch: {e:?}")))?;
            self.graph = Some(g);
        }
        Ok(&self.logits_buf)
    }
}
