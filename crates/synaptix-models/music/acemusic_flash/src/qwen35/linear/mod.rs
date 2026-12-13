use synaptix_core::{dtype::DType, tensor::quant::QuantWeight, tensor::Tensor};

use crate::{loader::Comp, R};

pub enum LinearWeight {
    Dense(Tensor),
    Quant(QuantWeight),
}

pub struct Linear {
    weight: LinearWeight,
    bias: Option<Tensor>,
    out_features: usize,
}

impl Linear {
    pub fn load(comp: &Comp, prefix: &str, has_bias: bool, dtype: DType) -> R<Self> {
        let w_key = format!("{prefix}.weight");
        let (weight, out_features) = if let Some(qw_res) = comp.prequant(&w_key) {
            let qw = qw_res?;
            let n = qw.n();
            (LinearWeight::Quant(qw), n)
        } else {
            let t = comp.get(&w_key, dtype)?;
            let n = t.dims()[0];
            (LinearWeight::Dense(t), n)
        };
        let bias = if has_bias {
            Some(comp.get(&format!("{prefix}.bias"), dtype)?)
        } else {
            None
        };
        Ok(Self { weight, bias, out_features })
    }

    pub fn from_dense(weight: Tensor, bias: Option<Tensor>) -> Self {
        let out_features = weight.dims()[0];
        Self {
            weight: LinearWeight::Dense(weight),
            bias,
            out_features,
        }
    }

    pub fn out_features(&self) -> usize {
        self.out_features
    }

    pub fn dense_weight(&self) -> Option<&Tensor> {
        match &self.weight {
            LinearWeight::Dense(t) => Some(t),
            LinearWeight::Quant(_) => None,
        }
    }

    pub fn forward(&self, x: &Tensor) -> R<Tensor> {
        let dims = x.dims().to_vec();
        let last = dims[dims.len() - 1];
        let rows: usize = dims[..dims.len() - 1].iter().product();
        let x2 = if dims.len() == 2 && x.is_contiguous() {
            x.clone()
        } else {
            x.contiguous()?.reshape(vec![rows, last])?
        };
        let mut y = match &self.weight {
            LinearWeight::Dense(w) => {
                let x_in = if x2.dtype() == w.dtype() {
                    x2
                } else {
                    x2.to_dtype(w.dtype())?
                };
                x_in.linear(w)?
            }
            LinearWeight::Quant(qw) => {
                let dt = x2.dtype();
                let (xp, xs) = x2.mxfp8_quantize_act()?;
                xp.linear_quant_prequant(&xs, qw, rows, dt)?
            }
        };
        if let Some(b) = &self.bias {
            let b_cast = if b.dtype() == y.dtype() {
                b.clone()
            } else {
                b.to_dtype(y.dtype())?
            };
            y = y.broadcast_add(&b_cast.reshape(vec![1, self.out_features])?)?;
        }
        let mut out_dims = dims;
        let last_idx = out_dims.len() - 1;
        out_dims[last_idx] = self.out_features;
        Ok(y.reshape(out_dims)?)
    }
}
