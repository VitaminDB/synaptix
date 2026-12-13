use std::sync::Arc;

use synaptix_core::{
    device::{cuda::CudaGraph, Device},
    dtype::DType,
    grad::no_grad,
    tensor::Tensor,
};
use synaptix_infer::{graph_capture::GraphCapturer, InferError};

use crate::{
    qwen35::{gdn::GdnState, layer::LayerCache},
    FlashError, R,
};

struct SendGraph(Arc<CudaGraph>);
unsafe impl Send for SendGraph {}
unsafe impl Sync for SendGraph {}

pub struct TextDecodeGraph {
    tok_dev: Tensor,
    pos_dev: Tensor,
    tcache_dev: Tensor,
    pub out_logits: Tensor,
    pub out_top_idx: Tensor,
    pub cand_k: usize,
    graph: SendGraph,
}

impl TextDecodeGraph {
    pub fn capture<F>(
        device: Device,
        vocab: usize,
        cand_k: usize,
        init_pos: usize,
        caches: &mut [LayerCache],
        mut step: F,
    ) -> R<Self>
    where
        F: FnMut(&Tensor, &Tensor, &Tensor, &mut [LayerCache], &mut Tensor, &mut Tensor) -> R<()>,
    {
        let ord = match device {
            Device::Cuda(o) => o,
            _ => return Err(FlashError::Input("TextDecodeGraph requires CUDA".into())),
        };
        let p0 = init_pos as u32;
        let tok_dev = Tensor::zeros(vec![1], DType::U32, device)?;
        let pos_dev = Tensor::from_vec(vec![p0], vec![1], device)?;
        let tcache_dev = Tensor::from_vec(vec![p0 + 1], vec![1], device)?;
        let mut out_logits = Tensor::zeros(vec![1, vocab], DType::F32, device)?;
        let mut out_top_idx = Tensor::zeros(vec![1, cand_k], DType::U32, device)?;

        let saved = snapshot_linear(caches)?;
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let mut capturer = GraphCapturer::new(2);
        let graph = no_grad(|| {
            capturer.capture_with(&stream, |_s| {
                step(
                    &tok_dev,
                    &pos_dev,
                    &tcache_dev,
                    caches,
                    &mut out_logits,
                    &mut out_top_idx,
                )
                .map_err(|e| InferError::Other(e.to_string()))
            })
        })
        .map_err(|e| FlashError::Input(format!("text graph capture: {e}")))?;
        let _ = graph.upload();
        restore_linear(caches, &saved)?;

        Ok(Self {
            tok_dev,
            pos_dev,
            tcache_dev,
            out_logits,
            out_top_idx,
            cand_k,
            graph: SendGraph(graph),
        })
    }

    pub fn run(&mut self, token: u32, pos: usize) -> R<()> {
        let p = pos as u32;
        self.tok_dev.write_host_u32(&[token])?;
        self.pos_dev.write_host_u32(&[p])?;
        self.tcache_dev.write_host_u32(&[p + 1])?;
        self.graph
            .0
            .launch()
            .map_err(|e| FlashError::Input(format!("text graph launch: {e:?}")))
    }
}

pub struct VerifyGraph {
    toks_dev: Tensor,
    pos_dev: Tensor,
    loop_pos_dev: Tensor,
    tcache_dev: Tensor,
    pub out_logits: Tensor,
    pub out_top_idx: Tensor,
    pub out_taps: Tensor,
    pub n_rows: usize,
    pub cand_k: usize,
    graph: SendGraph,
}

impl VerifyGraph {
    #[allow(clippy::too_many_arguments)]
    pub fn capture<F>(
        device: Device,
        dtype: DType,
        n_rows: usize,
        vocab: usize,
        cand_k: usize,
        tap_dim: usize,
        init_pos: usize,
        caches: &mut [LayerCache],
        step_snaps: &mut [Option<Vec<GdnState>>],
        mut step: F,
    ) -> R<Self>
    where
        F: FnMut(
            &Tensor,
            &Tensor,
            &Tensor,
            &Tensor,
            &mut [LayerCache],
            &mut [Option<Vec<GdnState>>],
            &mut Tensor,
            &mut Tensor,
            &mut Tensor,
        ) -> R<()>,
    {
        let ord = match device {
            Device::Cuda(o) => o,
            _ => return Err(FlashError::Input("VerifyGraph requires CUDA".into())),
        };
        let p0 = init_pos as u32;
        let toks_dev = Tensor::zeros(vec![n_rows], DType::U32, device)?;
        let pos_dev = Tensor::from_vec(vec![p0], vec![1], device)?;
        let init_lp: Vec<u32> = (0..n_rows as u32).map(|i| p0 + i).collect();
        let loop_pos_dev = Tensor::from_vec(init_lp, vec![n_rows], device)?;
        let tcache_dev = Tensor::from_vec(vec![p0 + n_rows as u32], vec![1], device)?;
        let mut out_logits = Tensor::zeros(vec![n_rows, vocab], DType::F32, device)?;
        let mut out_top_idx = Tensor::zeros(vec![n_rows, cand_k], DType::U32, device)?;
        let mut out_taps = Tensor::zeros(vec![1, n_rows, tap_dim], dtype, device)?;

        let saved = snapshot_linear(caches)?;
        let stream = synaptix_core::device::cuda::default_stream(ord)?;
        let mut capturer = GraphCapturer::new(2);
        let graph = no_grad(|| {
            capturer.capture_with(&stream, |_s| {
                step(
                    &toks_dev,
                    &pos_dev,
                    &loop_pos_dev,
                    &tcache_dev,
                    caches,
                    step_snaps,
                    &mut out_logits,
                    &mut out_top_idx,
                    &mut out_taps,
                )
                .map_err(|e| InferError::Other(e.to_string()))
            })
        })
        .map_err(|e| FlashError::Input(format!("verify graph capture: {e}")))?;
        let _ = graph.upload();
        restore_linear(caches, &saved)?;

        Ok(Self {
            toks_dev,
            pos_dev,
            loop_pos_dev,
            tcache_dev,
            out_logits,
            out_top_idx,
            out_taps,
            n_rows,
            cand_k,
            graph: SendGraph(graph),
        })
    }

    pub fn run(&mut self, tokens: &[u32], pos: usize) -> R<()> {
        let p = pos as u32;
        let lp: Vec<u32> = (0..self.n_rows as u32).map(|i| p + i).collect();
        self.toks_dev.write_host_u32(tokens)?;
        self.pos_dev.write_host_u32(&[p])?;
        self.loop_pos_dev.write_host_u32(&lp)?;
        self.tcache_dev.write_host_u32(&[p + self.n_rows as u32])?;
        self.graph
            .0
            .launch()
            .map_err(|e| FlashError::Input(format!("verify graph launch: {e:?}")))
    }
}

fn snapshot_linear(caches: &[LayerCache]) -> R<Vec<Option<GdnState>>> {
    let mut out = Vec::with_capacity(caches.len());
    for c in caches {
        match c {
            LayerCache::Linear(g) => out.push(Some(g.snapshot()?)),
            LayerCache::Full(_) => out.push(None),
        }
    }
    Ok(out)
}

fn restore_linear(caches: &mut [LayerCache], saved: &[Option<GdnState>]) -> R<()> {
    for (c, s) in caches.iter_mut().zip(saved.iter()) {
        if let (LayerCache::Linear(g), Some(st)) = (c, s) {
            g.restore(st)?;
        }
    }
    Ok(())
}
