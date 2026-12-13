pub mod attn;
pub mod gdn;
pub mod layer;
pub mod linear;
pub mod mlp;
pub mod norm;

use synaptix_core::{device::Device, dtype::DType, tensor::Tensor};
use synaptix_ops::pos::rope::{apply_rope_with_cossin, RopeLayout};

use crate::R;

pub struct RopeTable {
    cos: Tensor,
    sin: Tensor,
    cos_dup: Tensor,
    sin_dup: Tensor,
    rotary_dim: usize,
    max_len: usize,
    theta: f64,
    device: Device,
    dtype: DType,
}

impl RopeTable {
    pub fn new(rotary_dim: usize, theta: f64, max_len: usize, device: Device, dtype: DType) -> R<Self> {
        let (cos, sin, cos_dup, sin_dup) = build_cos_sin(rotary_dim, theta, max_len, device, dtype)?;
        Ok(Self {
            cos,
            sin,
            cos_dup,
            sin_dup,
            rotary_dim,
            max_len,
            theta,
            device,
            dtype,
        })
    }

    pub fn ensure_len(&mut self, needed: usize) -> R<()> {
        if needed <= self.max_len {
            return Ok(());
        }
        let next = needed.next_power_of_two().max(self.max_len * 2);
        let (cos, sin, cos_dup, sin_dup) =
            build_cos_sin(self.rotary_dim, self.theta, next, self.device, self.dtype)?;
        self.cos = cos;
        self.sin = sin;
        self.cos_dup = cos_dup;
        self.sin_dup = sin_dup;
        self.max_len = next;
        Ok(())
    }

    pub fn apply_dev(&self, x: &Tensor, start_pos: &Tensor) -> R<Tensor> {
        Ok(x.rope_apply_dev(&self.cos_dup, &self.sin_dup, start_pos, self.rotary_dim)?)
    }

    pub fn apply(&self, x: &Tensor, offset: usize) -> R<Tensor> {
        let dims = x.dims();
        let seq = dims[2];
        let head_dim = dims[3];
        let cos = self.cos.narrow(0, offset, seq)?;
        let sin = self.sin.narrow(0, offset, seq)?;
        if self.rotary_dim >= head_dim {
            Ok(apply_rope_with_cossin(x, &cos, &sin, RopeLayout::Split)?)
        } else {
            let x_rot = x.narrow(3, 0, self.rotary_dim)?.contiguous()?;
            let x_pass = x
                .narrow(3, self.rotary_dim, head_dim - self.rotary_dim)?
                .contiguous()?;
            let rotated = apply_rope_with_cossin(&x_rot, &cos, &sin, RopeLayout::Split)?;
            Ok(Tensor::cat(&[&rotated, &x_pass], 3)?)
        }
    }
}

fn build_cos_sin(
    rotary_dim: usize,
    theta: f64,
    max_len: usize,
    device: Device,
    dtype: DType,
) -> R<(Tensor, Tensor, Tensor, Tensor)> {
    let half = rotary_dim / 2;
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| 1.0 / theta.powf((2 * i) as f64 / rotary_dim as f64))
        .collect();
    let mut cos_v = Vec::with_capacity(max_len * half);
    let mut sin_v = Vec::with_capacity(max_len * half);
    for pos in 0..max_len {
        let p = pos as f64;
        for &inv in &inv_freq {
            let ang = p * inv;
            cos_v.push(ang.cos() as f32);
            sin_v.push(ang.sin() as f32);
        }
    }
    let cos = Tensor::from_vec(cos_v, vec![max_len, half], device)?;
    let sin = Tensor::from_vec(sin_v, vec![max_len, half], device)?;
    let cos_dup = Tensor::cat(&[&cos, &cos], 1)?.to_dtype(dtype)?;
    let sin_dup = Tensor::cat(&[&sin, &sin], 1)?.to_dtype(dtype)?;
    Ok((cos, sin, cos_dup, sin_dup))
}
