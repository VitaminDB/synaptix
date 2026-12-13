use synaptix_core::{dtype::DType, tensor::Tensor};
use synaptix_ops::activation::silu;

use crate::{loader::Comp, qwen35::linear::Linear, R};

pub struct Qwen35Mlp {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

impl Qwen35Mlp {
    pub fn load(comp: &Comp, prefix: &str, dtype: DType) -> R<Self> {
        Ok(Self {
            gate_proj: Linear::load(comp, &format!("{prefix}.gate_proj"), false, dtype)?,
            up_proj: Linear::load(comp, &format!("{prefix}.up_proj"), false, dtype)?,
            down_proj: Linear::load(comp, &format!("{prefix}.down_proj"), false, dtype)?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> R<Tensor> {
        let g = silu(&self.gate_proj.forward(x)?)?;
        let u = self.up_proj.forward(x)?;
        let h = g.mul(&u)?;
        self.down_proj.forward(&h)
    }
}
