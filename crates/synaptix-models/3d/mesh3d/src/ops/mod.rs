use crate::error::Result;
use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;

pub fn linear_proj(x: &Tensor, w: &Tensor, b: Option<&Tensor>) -> Result<Tensor> {
    let y = x.matmul(&w.t()?)?;
    if let Some(bias) = b {
        Ok(y.broadcast_add(bias)?)
    } else {
        Ok(y)
    }
}

pub fn randn_seeded(shape: &[usize], seed: u64, dev: Device, dt: DType) -> Result<Tensor> {
    let total: usize = shape.iter().product();
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(total);
    let mut next_u = || -> f32 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = ((state >> 40) as u32).max(1);
        (bits as f32) / 16777216.0
    };
    while out.len() < total {
        let u1 = next_u().clamp(1e-6, 0.999999);
        let u2 = next_u();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f32::consts::TAU * u2;
        out.push(r * theta.cos());
        if out.len() < total {
            out.push(r * theta.sin());
        }
    }
    Ok(Tensor::from_vec(out, shape, dev)?.to_dtype(dt)?)
}
