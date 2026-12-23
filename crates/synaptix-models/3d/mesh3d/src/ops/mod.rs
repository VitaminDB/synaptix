use crate::error::{Mesh3dError, Result};
use safetensors::SafeTensors;
use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;

pub fn load_st_req(st: &SafeTensors<'_>, name: &str, dev: Device, dt: DType) -> Result<Tensor> {
    let v = st
        .tensor(name)
        .map_err(|_| Mesh3dError::Safetensors(format!("missing tensor {name}")))?;
    let src = match v.dtype() {
        safetensors::Dtype::F32 => DType::F32,
        safetensors::Dtype::F16 => DType::F16,
        safetensors::Dtype::BF16 => DType::BF16,
        other => return Err(Mesh3dError::Safetensors(format!("unsupported dtype {other:?}"))),
    };
    Ok(Tensor::from_raw_bytes(v.data().to_vec(), v.shape(), src, Device::Cpu)?
        .to_device(dev)?
        .to_dtype(dt)?)
}

pub fn load_st_opt(
    st: &SafeTensors<'_>,
    name: &str,
    dev: Device,
    dt: DType,
) -> Result<Option<Tensor>> {
    if st.tensor(name).is_err() {
        return Ok(None);
    }
    Ok(Some(load_st_req(st, name, dev, dt)?))
}

pub fn linear_proj(x: &Tensor, w: &Tensor, b: Option<&Tensor>) -> Result<Tensor> {
    Ok(x.linear_bias_residual(w, b, None)?)
}

pub fn linear_proj_res(
    x: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
    residual: &Tensor,
) -> Result<Tensor> {
    Ok(x.linear_bias_residual(w, b, Some(residual))?)
}

pub fn randn_seeded(shape: &[usize], seed: u64, dev: Device, dt: DType) -> Result<Tensor> {
    Ok(Tensor::randn_seeded_dtype(shape.to_vec(), seed, dev, dt)?)
}

pub fn timestep_embed_sin_cos(t: f32, dim: usize, dev: Device, dt: DType) -> Result<Tensor> {
    let half = dim / 2;
    let mut v = Vec::with_capacity(dim);
    for i in 0..half {
        let freq = (-((10000.0f32).ln()) * (i as f32) / (half.max(1) as f32)).exp();
        v.push((t * freq).sin());
    }
    for i in 0..half {
        let freq = (-((10000.0f32).ln()) * (i as f32) / (half.max(1) as f32)).exp();
        v.push((t * freq).cos());
    }
    Ok(Tensor::from_vec(v, (1, dim), dev)?.to_dtype(dt)?)
}
