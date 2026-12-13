use synaptix_core::{
    dtype::DType,
    error::{Result, SynaptixError},
    tensor::Tensor,
};

use crate::conv::conv2d;

pub fn pack_conv_transpose2d_weight(weight: &Tensor, stride: (usize, usize)) -> Result<Tensor> {
    if weight.rank() != 4 {
        return Err(SynaptixError::Unsupported(
            "conv_transpose2d: weight [C_in,C_out,KH,KW]",
        ));
    }
    let (c_in, c_out, kh, kw) = (
        weight.dims()[0],
        weight.dims()[1],
        weight.dims()[2],
        weight.dims()[3],
    );
    let (sh, sw) = (stride.0.max(1), stride.1.max(1));
    let k_sub_h = kh.div_ceil(sh);
    let k_sub_w = kw.div_ceil(sw);
    let dev = weight.device();
    let dtype = weight.dtype();
    let src: Vec<f32> = weight.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
    let out_ch = c_out * sh * sw;
    let mut dst = vec![0.0f32; out_ch * c_in * k_sub_h * k_sub_w];

    for ci in 0..c_in {
        for co in 0..c_out {
            for rh in 0..sh {
                for rw in 0..sw {
                    let oc = (co * sh + rh) * sw + rw;
                    for mh in 0..k_sub_h {
                        let kh_i = (k_sub_h - 1 - mh) * sh + rh;
                        if kh_i >= kh {
                            continue;
                        }
                        for mw in 0..k_sub_w {
                            let kw_i = (k_sub_w - 1 - mw) * sw + rw;
                            if kw_i >= kw {
                                continue;
                            }
                            let s_idx = ((ci * c_out + co) * kh + kh_i) * kw + kw_i;
                            let d_idx = ((oc * c_in + ci) * k_sub_h + mh) * k_sub_w + mw;
                            dst[d_idx] = src[s_idx];
                        }
                    }
                }
            }
        }
    }

    Tensor::from_vec(dst, vec![out_ch, c_in, k_sub_h, k_sub_w], dev)?.to_dtype(dtype)
}

pub fn conv_transpose2d_packed(
    input: &Tensor,
    packed_weight: &Tensor,
    bias: Option<&Tensor>,
    orig_kernel: (usize, usize),
    stride: (usize, usize),
    padding: (usize, usize),
) -> Result<Tensor> {
    if input.rank() != 4 || packed_weight.rank() != 4 {
        return Err(SynaptixError::Unsupported(
            "conv_transpose2d_packed: rank 4 required",
        ));
    }
    let (b, c_in, h, w) = (
        input.dims()[0],
        input.dims()[1],
        input.dims()[2],
        input.dims()[3],
    );
    let (sh, sw) = (stride.0.max(1), stride.1.max(1));
    let (ph, pw) = padding;
    let (kh, kw) = orig_kernel;
    let out_ch_packed = packed_weight.dims()[0];
    let c_in_w = packed_weight.dims()[1];
    let k_sub_h = packed_weight.dims()[2];
    let k_sub_w = packed_weight.dims()[3];
    if c_in != c_in_w || out_ch_packed % (sh * sw) != 0 {
        return Err(SynaptixError::shape_mismatch(input.dims(), packed_weight.dims()));
    }
    let c_out = out_ch_packed / (sh * sw);
    let out_h_full = (h - 1) * sh + kh;
    let out_w_full = (w - 1) * sw + kw;
    if out_h_full <= 2 * ph || out_w_full <= 2 * pw {
        return Err(SynaptixError::Unsupported("conv_transpose2d: output smaller than padding"));
    }
    let out_h = out_h_full - 2 * ph;
    let out_w = out_w_full - 2 * pw;

    let y = conv2d(
        input,
        packed_weight,
        None,
        (1, 1),
        (k_sub_h - 1, k_sub_w - 1),
        (1, 1),
    )?;
    if let Ok(fast) = y.pixel_shuffle_crop_bias(bias, (sh, sw), (ph, pw), (out_h, out_w)) {
        return Ok(fast);
    }
    let h_q = y.dims()[2];
    let w_q = y.dims()[3];
    let mut out = if sh == 1 && sw == 1 {
        y
    } else {
        y.reshape(vec![b, c_out, sh, sw, h_q, w_q])?
            .permute(vec![0, 1, 4, 2, 5, 3])?
            .contiguous()?
            .reshape(vec![b, c_out, h_q * sh, w_q * sw])?
    };
    if ph > 0 || out.dims()[2] != out_h {
        out = out.narrow(2, ph, out_h)?;
    }
    if pw > 0 || out.dims()[3] != out_w {
        out = out.narrow(3, pw, out_w)?;
    }
    out = out.contiguous()?;
    if let Some(bt) = bias {
        let b_shaped = bt.reshape(vec![1, c_out, 1, 1])?;
        out = out.broadcast_add(&b_shaped)?;
    }
    Ok(out)
}

pub fn conv_transpose2d(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    stride: (usize, usize),
    padding: (usize, usize),
) -> Result<Tensor> {
    if weight.rank() != 4 {
        return Err(SynaptixError::Unsupported(
            "conv_transpose2d: weight [C_in,C_out,KH,KW]",
        ));
    }
    let orig_kernel = (weight.dims()[2], weight.dims()[3]);
    let packed = pack_conv_transpose2d_weight(weight, stride)?;
    conv_transpose2d_packed(input, &packed, bias, orig_kernel, stride, padding)
}

#[cfg(test)]
mod tests {
    use super::*;
    use synaptix_core::device::Device;

    fn naive_conv_transpose2d(
        x: &[f32],
        w: &[f32],
        b_ch: Option<&[f32]>,
        dims: (usize, usize, usize, usize),
        c_out: usize,
        k: (usize, usize),
        s: (usize, usize),
        p: (usize, usize),
    ) -> (Vec<f32>, usize, usize) {
        let (batch, c_in, h, wi) = dims;
        let (kh, kw) = k;
        let (sh, sw) = s;
        let (ph, pw) = p;
        let full_h = (h - 1) * sh + kh;
        let full_w = (wi - 1) * sw + kw;
        let out_h = full_h - 2 * ph;
        let out_w = full_w - 2 * pw;
        let mut full = vec![0.0f32; batch * c_out * full_h * full_w];
        for bi in 0..batch {
            for ci in 0..c_in {
                for hi in 0..h {
                    for wj in 0..wi {
                        let xv = x[((bi * c_in + ci) * h + hi) * wi + wj];
                        for co in 0..c_out {
                            for ki in 0..kh {
                                for kj in 0..kw {
                                    let oh = hi * sh + ki;
                                    let ow = wj * sw + kj;
                                    let wv = w[((ci * c_out + co) * kh + ki) * kw + kj];
                                    full[((bi * c_out + co) * full_h + oh) * full_w + ow] += xv * wv;
                                }
                            }
                        }
                    }
                }
            }
        }
        let mut out = vec![0.0f32; batch * c_out * out_h * out_w];
        for bi in 0..batch {
            for co in 0..c_out {
                let bv = b_ch.map(|b| b[co]).unwrap_or(0.0);
                for oh in 0..out_h {
                    for ow in 0..out_w {
                        out[((bi * c_out + co) * out_h + oh) * out_w + ow] =
                            full[((bi * c_out + co) * full_h + (oh + ph)) * full_w + (ow + pw)] + bv;
                    }
                }
            }
        }
        (out, out_h, out_w)
    }

    #[test]
    fn matches_naive_for_decoder_shapes() {
        synaptix_kernels_cpu::ensure_registered();
        let cases = [
            ((1, 3, 4, 4), 2, (3, 3), (1, 1), (1, 1)),
            ((1, 4, 5, 4), 3, (4, 4), (2, 2), (1, 1)),
            ((1, 3, 4, 5), 4, (3, 4), (1, 2), (1, 1)),
            ((1, 2, 4, 3), 3, (3, 8), (1, 4), (1, 2)),
        ];
        for (dims, c_out, k, s, p) in cases {
            let (b, c_in, h, w) = dims;
            let x_data: Vec<f32> = (0..b * c_in * h * w).map(|i| ((i * 7 + 3) % 19) as f32 * 0.1 - 0.9).collect();
            let w_data: Vec<f32> = (0..c_in * c_out * k.0 * k.1).map(|i| ((i * 11 + 5) % 23) as f32 * 0.05 - 0.5).collect();
            let b_data: Vec<f32> = (0..c_out).map(|i| i as f32 * 0.25 - 0.3).collect();
            let (ref_out, oh, ow) = naive_conv_transpose2d(&x_data, &w_data, Some(&b_data), dims, c_out, k, s, p);
            let xt = Tensor::from_vec(x_data, vec![b, c_in, h, w], Device::Cpu).unwrap();
            let wt = Tensor::from_vec(w_data, vec![c_in, c_out, k.0, k.1], Device::Cpu).unwrap();
            let bt = Tensor::from_vec(b_data, vec![c_out], Device::Cpu).unwrap();
            let got = conv_transpose2d(&xt, &wt, Some(&bt), s, p).unwrap();
            assert_eq!(got.dims(), &[b, c_out, oh, ow]);
            let got_v: Vec<f32> = got.flatten_all().unwrap().to_vec1().unwrap();
            let max_diff = ref_out
                .iter()
                .zip(got_v.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-4, "case {k:?} {s:?} {p:?}: max_diff={max_diff}");
        }
    }
}
