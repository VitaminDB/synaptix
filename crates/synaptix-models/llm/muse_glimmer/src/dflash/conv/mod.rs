use synaptix_core::tensor::Tensor;
use synaptix_llm_common::model::ModelError;
use synaptix_llm_common::weights::QLinear;

pub(crate) struct BlockConv {
    pub base: Tensor,
    pub proj: QLinear,
    pub taps: usize,
    pub groups: usize,
    pub group: usize,
}

impl BlockConv {
    pub fn delta(&self, x: &Tensor) -> Result<Tensor, ModelError> {
        let bs = x.dims()[1];
        self.proj
            .forward(x)?
            .reshape(vec![bs, 2, self.taps, self.groups])
            .map_err(|e| ModelError::Forward(e.to_string()))
    }

    pub fn apply(&self, x: &Tensor, delta: &Tensor, side: usize) -> Result<Tensor, ModelError> {
        let d = x.dims().to_vec();
        let (bs, h) = (d[1], d[2]);
        let x2 = x
            .contiguous()
            .and_then(|t| t.reshape(vec![bs, h]))
            .map_err(|e| ModelError::Forward(e.to_string()))?;
        x2.dflash_block_conv(delta, &self.base, side, self.taps, self.groups, self.group)
            .and_then(|t| t.reshape(d))
            .map_err(|e| ModelError::Forward(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use synaptix_core::device::Device;
    use synaptix_core::dtype::DType;
    use synaptix_core::tensor::Tensor;

    fn ref_conv(
        x: &[f32],
        delta: &[f32],
        base: &[f32],
        bs: usize,
        h: usize,
        taps: usize,
        groups: usize,
        group: usize,
        side: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; bs * h];
        for pos in 0..bs {
            let lim = taps.min(pos + 1);
            for col in 0..h {
                let g = col / group;
                let mut acc = 0.0f32;
                for t in 0..lim {
                    let bv = base[(side * taps + t) * h + col];
                    let dv = delta[((pos * 2 + side) * taps + t) * groups + g];
                    let xv = x[(pos - t) * h + col];
                    acc += (bv + dv) * xv;
                }
                out[pos * h + col] = acc;
            }
        }
        out
    }

    #[test]
    fn block_conv_matches_reference_cpu_and_cuda() {
        synaptix_kernels_cpu::ensure_registered();
        synaptix_kernels_cuda::ensure_registered();
        let (bs, taps, groups, group) = (16usize, 2usize, 8usize, 16usize);
        let h = groups * group;
        let x_v: Vec<f32> = (0..bs * h).map(|i| ((i % 29) as f32 - 14.0) * 0.07).collect();
        let d_v: Vec<f32> = (0..bs * 2 * taps * groups)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.05)
            .collect();
        let b_v: Vec<f32> = (0..2 * taps * h)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.06)
            .collect();
        for side in [0usize, 1usize] {
            let want = ref_conv(&x_v, &d_v, &b_v, bs, h, taps, groups, group, side);
            let xt = Tensor::from_vec(x_v.clone(), vec![bs, h], Device::Cpu).unwrap();
            let dt = Tensor::from_vec(d_v.clone(), vec![bs, 2, taps, groups], Device::Cpu).unwrap();
            let bt = Tensor::from_vec(b_v.clone(), vec![2, taps, h], Device::Cpu).unwrap();
            let got = xt
                .dflash_block_conv(&dt, &bt, side, taps, groups, group)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let max_err = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_err < 1e-5, "cpu f32 side={side} max_err={max_err}");

            if let Ok(xc) = xt.to_device(Device::Cuda(0)) {
                let dc = dt.to_device(Device::Cuda(0)).unwrap();
                let bc = bt.to_device(Device::Cuda(0)).unwrap();
                let got_c = xc
                    .dflash_block_conv(&dc, &bc, side, taps, groups, group)
                    .unwrap()
                    .to_device(Device::Cpu)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                let max_err_c = got_c
                    .iter()
                    .zip(&want)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(max_err_c < 1e-5, "cuda f32 side={side} max_err={max_err_c}");

                let xb = xc.to_dtype(DType::BF16).unwrap();
                let db = dc.to_dtype(DType::BF16).unwrap();
                let bb = bc.to_dtype(DType::BF16).unwrap();
                let got_b = xb
                    .dflash_block_conv(&db, &bb, side, taps, groups, group)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .to_device(Device::Cpu)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                let max_err_b = got_b
                    .iter()
                    .zip(&want)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(max_err_b < 2e-2, "cuda bf16 side={side} max_err={max_err_b}");
            }
        }
    }
}
