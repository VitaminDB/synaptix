use synaptix_core::{device::Device, dtype::DType, tensor::Tensor};

use crate::{config::LoopConfig, loader::Comp, qwen35::linear::Linear, R};

pub struct LoopBoundary {
    projection: Linear,
    scale: Tensor,
    decay: Tensor,
    initial_state: Tensor,
    ortho_eps: Option<f32>,
    hidden_size: usize,
    device: Device,
    dtype: DType,
}

impl LoopBoundary {
    pub fn load(
        comp: &Comp,
        cfg: &LoopConfig,
        hidden_size: usize,
        max_pos: usize,
        dtype: DType,
    ) -> R<Self> {
        let device = comp.device();
        let proj_w = comp.get("projection.weight", dtype)?;
        let projection = Linear::from_dense(proj_w, None);
        let dt_bias: Vec<f32> = comp.get("dt_bias", DType::F32)?.flatten_all()?.to_vec1()?;
        let log_a: Vec<f32> = comp.get("log_a", DType::F32)?.flatten_all()?.to_vec1()?;

        let mut scale_v = Vec::with_capacity(hidden_size);
        let mut decay_v = Vec::with_capacity(hidden_size);
        for i in 0..hidden_size {
            let sp = softplus(dt_bias[i]);
            scale_v.push(sp);
            decay_v.push((-sp * log_a[i].exp()).exp());
        }
        let scale = Tensor::from_vec(scale_v, vec![1, 1, hidden_size], device)?.to_dtype(dtype)?;
        let decay = Tensor::from_vec(decay_v, vec![1, 1, hidden_size], device)?.to_dtype(dtype)?;
        let initial_state = build_initial_state(max_pos, hidden_size, device, dtype)?;
        Ok(Self {
            projection,
            scale,
            decay,
            initial_state,
            ortho_eps: cfg.ortho_epsilon(),
            hidden_size,
            device,
            dtype,
        })
    }

    pub fn ensure_len(&mut self, needed: usize) -> R<()> {
        if needed <= self.initial_state.dims()[0] {
            return Ok(());
        }
        let next = needed.next_power_of_two().max(self.initial_state.dims()[0] * 2);
        self.initial_state = build_initial_state(next, self.hidden_size, self.device, self.dtype)?;
        Ok(())
    }

    pub fn compute_write(&self, hidden: &Tensor) -> R<Tensor> {
        let proj = self.projection.forward(hidden)?;
        Ok(proj.broadcast_mul(&self.scale)?)
    }

    pub fn inject_first(&self, write: &Tensor, start_pos: usize, len: usize) -> R<Tensor> {
        let init = self
            .initial_state
            .narrow(0, start_pos, len)?
            .contiguous()?
            .unsqueeze(0)?;
        self.mix(&init, write)
    }

    pub fn inject_first_dev(&self, write: &Tensor, pos_ids: &Tensor) -> R<Tensor> {
        let init = self.initial_state.embed_gather(pos_ids)?.unsqueeze(0)?;
        self.mix(&init, write)
    }

    pub fn inject_next(&self, state: &Tensor, write: &Tensor) -> R<Tensor> {
        self.mix(state, write)
    }

    fn mix(&self, state: &Tensor, write: &Tensor) -> R<Tensor> {
        let retained = state.broadcast_mul(&self.decay)?;
        let retained = if let Some(eps) = self.ortho_eps {
            let v = retained.to_dtype(DType::F32)?;
            let a = write.to_dtype(DType::F32)?;
            let num = v.mul(&a)?.sum_keepdim(2)?;
            let den = a.mul(&a)?.sum_keepdim(2)?.affine(1.0, eps)?;
            let coeff = num.div(&den)?;
            v.sub(&a.broadcast_mul(&coeff)?)?.to_dtype(retained.dtype())?
        } else {
            retained
        };
        Ok(retained.add(write)?)
    }
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

fn build_initial_state(
    max_pos: usize,
    hidden_size: usize,
    device: Device,
    dtype: DType,
) -> R<Tensor> {
    let total = max_pos * hidden_size;
    let inv_sqrt = (hidden_size as f32).sqrt().recip();
    let mut data = Vec::with_capacity(total);
    let mut rng = 42u64.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next_u64 = || -> u64 {
        rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    while data.len() < total {
        let u1 = ((next_u64() >> 11) as f64 + 0.5) * (1.0 / ((1u64 << 53) as f64));
        let u2 = ((next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        data.push((r * theta.cos()) as f32 * inv_sqrt);
        if data.len() < total {
            data.push((r * theta.sin()) as f32 * inv_sqrt);
        }
    }
    Ok(Tensor::from_vec(data, vec![max_pos, hidden_size], device)?.to_dtype(dtype)?)
}
