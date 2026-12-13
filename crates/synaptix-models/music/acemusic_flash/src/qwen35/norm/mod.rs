use synaptix_core::{dtype::DType, tensor::Tensor};
use synaptix_ops::norm::rms_norm;

use crate::{loader::Comp, R};

pub struct Qwen35RmsNorm {
    weight: Tensor,
    eps: f32,
}

impl Qwen35RmsNorm {
    pub fn load(comp: &Comp, key: &str, eps: f32, dtype: DType) -> R<Self> {
        let w = comp.get(key, DType::F32)?.add_scalar(1.0)?.to_dtype(dtype)?;
        Ok(Self { weight: w, eps })
    }

    pub fn forward(&self, x: &Tensor) -> R<Tensor> {
        Ok(rms_norm(x, &self.weight, self.eps)?)
    }
}

pub fn gated_rms_norm(x: &Tensor, gate: &Tensor, weight: &Tensor, eps: f32) -> R<Tensor> {
    let normed = rms_norm(x, weight, eps)?;
    Ok(normed.mul(&gate.silu()?)?)
}
