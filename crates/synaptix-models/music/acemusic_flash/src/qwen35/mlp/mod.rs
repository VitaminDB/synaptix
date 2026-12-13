use synaptix_core::{dtype::DType, tensor::Tensor};
use synaptix_ops::activation::silu;

use crate::{loader::Comp, qwen35::linear::Linear, R};

pub struct Qwen35Mlp {
    gate_up: Linear,
    down_proj: Linear,
    intermediate: usize,
}

impl Qwen35Mlp {
    pub fn load(comp: &Comp, prefix: &str, dtype: DType) -> R<Self> {
        let g = comp.get(&format!("{prefix}.gate_proj.weight"), dtype)?;
        let u = comp.get(&format!("{prefix}.up_proj.weight"), dtype)?;
        let intermediate = g.dims()[0];
        let gu = Tensor::cat(&[&g, &u], 0)?;
        Ok(Self {
            gate_up: Linear::from_dense(gu, None),
            down_proj: Linear::load(comp, &format!("{prefix}.down_proj"), false, dtype)?,
            intermediate,
        })
    }

    pub fn forward(&self, x: &Tensor) -> R<Tensor> {
        let gu = self.gate_up.forward(x)?;
        let last = gu.rank() - 1;
        let g = gu.narrow(last, 0, self.intermediate)?.contiguous()?;
        let u = gu.narrow(last, self.intermediate, self.intermediate)?.contiguous()?;
        let h = silu(&g)?.mul(&u)?;
        self.down_proj.forward(&h)
    }
}
