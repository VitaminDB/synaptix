use crate::error::{Mesh3dError, Result};
use safetensors::SafeTensors;
use synaptix_bundle::Bundle;
use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;
use synaptix_ops::{activation::silu, conv::conv3d, norm::group_norm};

struct ResBlock3d {
    norm1_w: Tensor,
    norm1_b: Tensor,
    conv1_w: Tensor,
    conv1_b: Tensor,
    norm2_w: Tensor,
    norm2_b: Tensor,
    conv2_w: Tensor,
    conv2_b: Tensor,
}

struct Upsample3d {
    conv_w: Tensor,
    conv_b: Tensor,
}

pub struct SparseStructureDecoder {
    in_w: Tensor,
    in_b: Tensor,
    mid: [ResBlock3d; 2],
    b0: [ResBlock3d; 2],
    up0: Upsample3d,
    b1: [ResBlock3d; 2],
    up1: Upsample3d,
    b2: [ResBlock3d; 2],
    out_norm_w: Tensor,
    out_norm_b: Tensor,
    out_w: Tensor,
    out_b: Tensor,
}

use crate::ops::load_st_req as load_req;

fn load_res(st: &SafeTensors<'_>, prefix: &str, dev: Device, dt: DType) -> Result<ResBlock3d> {
    Ok(ResBlock3d {
        norm1_w: load_req(st, &format!("{prefix}.norm1.weight"), dev, dt)?,
        norm1_b: load_req(st, &format!("{prefix}.norm1.bias"), dev, dt)?,
        conv1_w: load_req(st, &format!("{prefix}.conv1.weight"), dev, dt)?,
        conv1_b: load_req(st, &format!("{prefix}.conv1.bias"), dev, dt)?,
        norm2_w: load_req(st, &format!("{prefix}.norm2.weight"), dev, dt)?,
        norm2_b: load_req(st, &format!("{prefix}.norm2.bias"), dev, dt)?,
        conv2_w: load_req(st, &format!("{prefix}.conv2.weight"), dev, dt)?,
        conv2_b: load_req(st, &format!("{prefix}.conv2.bias"), dev, dt)?,
    })
}

fn load_up(st: &SafeTensors<'_>, prefix: &str, dev: Device, dt: DType) -> Result<Upsample3d> {
    Ok(Upsample3d {
        conv_w: load_req(st, &format!("{prefix}.conv.weight"), dev, dt)?,
        conv_b: load_req(st, &format!("{prefix}.conv.bias"), dev, dt)?,
    })
}

fn run_res(x: &Tensor, b: &ResBlock3d) -> Result<Tensor> {
    let ch = x.dims()[1];
    let groups = 32usize.min(ch);
    let h = silu(&group_norm(x, Some(&b.norm1_w), Some(&b.norm1_b), groups, 1e-6)?)?;
    let h = conv3d(&h, &b.conv1_w, Some(&b.conv1_b), (1, 1, 1), (1, 1, 1), (1, 1, 1))?;
    let h = silu(&group_norm(&h, Some(&b.norm2_w), Some(&b.norm2_b), groups, 1e-6)?)?;
    let h = conv3d(&h, &b.conv2_w, Some(&b.conv2_b), (1, 1, 1), (1, 1, 1), (1, 1, 1))?;
    Ok(x.add(&h)?)
}

fn run_up(x: &Tensor, up: &Upsample3d) -> Result<Tensor> {
    let h = conv3d(x, &up.conv_w, Some(&up.conv_b), (1, 1, 1), (1, 1, 1), (1, 1, 1))?;
    let dims = h.dims();
    let (bs, c8, d, hh, w) = (dims[0], dims[1], dims[2], dims[3], dims[4]);
    let c = c8 / 8;
    let h = h.reshape(&[bs, c, 2, 2, 2, d, hh, w])?;
    let h = h.permute(&[0, 1, 5, 2, 6, 3, 7, 4])?.contiguous()?;
    Ok(h.reshape(&[bs, c, d * 2, hh * 2, w * 2])?)
}

impl SparseStructureDecoder {
    pub fn load(bundle: &Bundle, dev: Device, dt: DType) -> Result<Self> {
        let (slice, _) = bundle.tensors_slice_for("ss_dec")?;
        let st = SafeTensors::deserialize(slice)
            .map_err(|e| Mesh3dError::Safetensors(e.to_string()))?;
        Ok(Self {
            in_w: load_req(&st, "input_layer.weight", dev, dt)?,
            in_b: load_req(&st, "input_layer.bias", dev, dt)?,
            mid: [
                load_res(&st, "middle_block.0", dev, dt)?,
                load_res(&st, "middle_block.1", dev, dt)?,
            ],
            b0: [
                load_res(&st, "blocks.0", dev, dt)?,
                load_res(&st, "blocks.1", dev, dt)?,
            ],
            up0: load_up(&st, "blocks.2", dev, dt)?,
            b1: [
                load_res(&st, "blocks.3", dev, dt)?,
                load_res(&st, "blocks.4", dev, dt)?,
            ],
            up1: load_up(&st, "blocks.5", dev, dt)?,
            b2: [
                load_res(&st, "blocks.6", dev, dt)?,
                load_res(&st, "blocks.7", dev, dt)?,
            ],
            out_norm_w: load_req(&st, "out_layer.0.weight", dev, dt)?,
            out_norm_b: load_req(&st, "out_layer.0.bias", dev, dt)?,
            out_w: load_req(&st, "out_layer.2.weight", dev, dt)?,
            out_b: load_req(&st, "out_layer.2.bias", dev, dt)?,
        })
    }

    pub fn decode(&self, latent_seq: &Tensor, res: usize) -> Result<Tensor> {
        let ch = latent_seq.dims()[2];
        let x = latent_seq
            .reshape(&[1, res, res, res, ch])?
            .permute(&[0, 4, 1, 2, 3])?
            .contiguous()?;
        let mut h = conv3d(&x, &self.in_w, Some(&self.in_b), (1, 1, 1), (1, 1, 1), (1, 1, 1))?;
        h = run_res(&h, &self.mid[0])?;
        h = run_res(&h, &self.mid[1])?;
        h = run_res(&h, &self.b0[0])?;
        h = run_res(&h, &self.b0[1])?;
        h = run_up(&h, &self.up0)?;
        h = run_res(&h, &self.b1[0])?;
        h = run_res(&h, &self.b1[1])?;
        h = run_up(&h, &self.up1)?;
        h = run_res(&h, &self.b2[0])?;
        h = run_res(&h, &self.b2[1])?;
        let h = silu(&group_norm(&h, Some(&self.out_norm_w), Some(&self.out_norm_b), 32, 1e-6)?)?;
        Ok(conv3d(&h, &self.out_w, Some(&self.out_b), (1, 1, 1), (1, 1, 1), (1, 1, 1))?)
    }
}
