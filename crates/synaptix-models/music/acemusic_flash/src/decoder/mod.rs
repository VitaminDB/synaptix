use std::sync::Arc;

use num_complex::Complex32;
use rayon::prelude::*;
use rustfft::{Fft, FftPlanner};
use synaptix_core::{device::Device, dtype::DType, tensor::Tensor};
use synaptix_ops::conv::{
    conv2d, conv_transpose2d_packed, pack_conv_transpose2d_weight,
};

use crate::{config::DecoderConfig, loader::Comp, qwen35::linear::Linear, FlashError, R};

struct FoldedSnake {
    alpha_f32: Tensor,
    inv_beta_f32: Tensor,
    channels: usize,
    is_2d: bool,
}

impl FoldedSnake {
    fn load_1d(comp: &Comp, prefix: &str) -> R<Self> {
        let a = comp.get(&format!("{prefix}.alpha"), DType::F32)?.flatten_all()?.contiguous()?;
        let c = a.dims()[0];
        let b = comp.get(&format!("{prefix}.inverse_beta"), DType::F32)?.flatten_all()?.contiguous()?;
        Ok(Self {
            alpha_f32: a,
            inv_beta_f32: b,
            channels: c,
            is_2d: false,
        })
    }

    fn load_2d(comp: &Comp, prefix: &str) -> R<Self> {
        let a = comp.get(&format!("{prefix}.alpha"), DType::F32)?.flatten_all()?.contiguous()?;
        let f = a.dims()[0];
        let b = comp.get(&format!("{prefix}.inverse_beta"), DType::F32)?.flatten_all()?.contiguous()?;
        Ok(Self {
            alpha_f32: a,
            inv_beta_f32: b,
            channels: f,
            is_2d: true,
        })
    }

    fn forward(&self, x: &Tensor) -> R<Tensor> {
        let t_len = if self.is_2d { 1 } else { x.dims()[2] };
        Ok(x.snake_folded(&self.alpha_f32, &self.inv_beta_f32, self.channels, t_len)?)
    }
}

struct Bottleneck1d {
    act: FoldedSnake,
    conv1: Linear,
    act2: FoldedSnake,
    conv2: Linear,
    shortcut: Linear,
}

impl Bottleneck1d {
    fn load(comp: &Comp, prefix: &str, dtype: DType) -> R<Self> {
        Ok(Self {
            act: FoldedSnake::load_1d(comp, &format!("{prefix}.act"))?,
            conv1: Linear::load(comp, &format!("{prefix}.conv1"), true, dtype)?,
            act2: FoldedSnake::load_1d(comp, &format!("{prefix}.act2"))?,
            conv2: Linear::load(comp, &format!("{prefix}.conv2"), true, dtype)?,
            shortcut: Linear::load(comp, &format!("{prefix}.shortcut"), true, dtype)?,
        })
    }

    fn apply_conv1x1(lin: &Linear, x: &Tensor) -> R<Tensor> {
        let xt = x.transpose(1, 2)?.contiguous()?;
        let yt = lin.forward(&xt)?;
        Ok(yt.transpose(1, 2)?.contiguous()?)
    }

    fn forward(&self, x: &Tensor) -> R<Tensor> {
        let sc = Self::apply_conv1x1(&self.shortcut, x)?;
        let h = self.act.forward(x)?;
        let h = Self::apply_conv1x1(&self.conv1, &h)?;
        let h = self.act2.forward(&h)?;
        let h = Self::apply_conv1x1(&self.conv2, &h)?;
        Ok(h.add(&sc)?)
    }
}

struct DecoderBlock {
    act: FoldedSnake,
    conv1_w: Tensor,
    conv1_b: Tensor,
    tconv_packed_w: Tensor,
    tconv_b: Tensor,
    tconv_kernel: (usize, usize),
    tconv_pad: (usize, usize),
    stride: (usize, usize),
    proj_w: Option<Tensor>,
    proj_b: Option<Tensor>,
}

impl DecoderBlock {
    fn load(comp: &Comp, prefix: &str, stride: (usize, usize), dtype: DType) -> R<Self> {
        let act = FoldedSnake::load_2d(comp, &format!("{prefix}.act"))?;
        let conv1_w = comp
            .get(&format!("{prefix}.conv1.weight"), dtype)?
            .permute(vec![0, 3, 1, 2])?
            .contiguous()?;
        let conv1_b = comp.get(&format!("{prefix}.conv1.bias"), dtype)?;

        let kt = (2 * stride.0).max(3);
        let kf = (2 * stride.1).max(3);
        let pt = (kt - stride.0) / 2;
        let pf = (kf - stride.1) / 2;
        let tconv_raw = comp
            .get(&format!("{prefix}.transposed_conv.weight"), dtype)?
            .permute(vec![3, 0, 1, 2])?
            .contiguous()?;
        let tconv_packed_w = pack_conv_transpose2d_weight(&tconv_raw, stride)?;
        let tconv_b = comp.get(&format!("{prefix}.transposed_conv.bias"), dtype)?;

        let proj_key = format!("{prefix}.projection.weight");
        let (proj_w, proj_b) = if comp.has(&proj_key) {
            let pw = comp.get(&proj_key, dtype)?;
            let c_out = pw.dims()[0];
            let c_in = pw.dims()[1];
            let pw4 = pw.reshape(vec![c_out, c_in, 1, 1])?;
            let pb = comp.get(&format!("{prefix}.projection.bias"), dtype)?;
            (Some(pw4), Some(pb))
        } else {
            (None, None)
        };

        Ok(Self {
            act,
            conv1_w,
            conv1_b,
            tconv_packed_w,
            tconv_b,
            tconv_kernel: (kt, kf),
            tconv_pad: (pt, pf),
            stride,
            proj_w,
            proj_b,
        })
    }

    fn upsample_nearest_2d(x: &Tensor, stride: (usize, usize)) -> R<Tensor> {
        if let Ok(y) = x.upsample_nearest2d(stride) {
            return Ok(y);
        }
        let (st, sf) = stride;
        let mut out = x.clone();
        if st > 1 {
            let d = out.dims();
            let (b, c, h, w) = (d[0], d[1], d[2], d[3]);
            let exp = out.unsqueeze(3)?;
            let reps: Vec<&Tensor> = (0..st).map(|_| &exp).collect();
            out = Tensor::cat(&reps, 3)?.reshape(vec![b, c, h * st, w])?;
        }
        if sf > 1 {
            let d = out.dims();
            let (b, c, h, w) = (d[0], d[1], d[2], d[3]);
            let exp = out.unsqueeze(4)?;
            let reps: Vec<&Tensor> = (0..sf).map(|_| &exp).collect();
            out = Tensor::cat(&reps, 4)?.reshape(vec![b, c, h, w * sf])?;
        }
        Ok(out)
    }

    fn forward(&self, x: &Tensor) -> R<Tensor> {
        let mut shortcut = if let (Some(pw), Some(pb)) = (&self.proj_w, &self.proj_b) {
            conv2d(x, pw, Some(pb), (1, 1), (0, 0), (1, 1))?
        } else {
            x.clone()
        };
        if self.stride != (1, 1) {
            shortcut = Self::upsample_nearest_2d(&shortcut, self.stride)?;
        }

        let h = self.act.forward(x)?;
        let h = conv2d(&h, &self.conv1_w, Some(&self.conv1_b), (1, 1), (1, 1), (1, 1))?;
        let h = self.act.forward(&h)?;
        let mut h = conv_transpose2d_packed(
            &h,
            &self.tconv_packed_w,
            Some(&self.tconv_b),
            self.tconv_kernel,
            self.stride,
            self.tconv_pad,
        )?;
        let (sh_t, sh_f) = (shortcut.dims()[2], shortcut.dims()[3]);
        if h.dims()[2] != sh_t || h.dims()[3] != sh_f {
            let st = (h.dims()[2] - sh_t) / 2;
            let sf = (h.dims()[3] - sh_f) / 2;
            h = h.narrow(2, st, sh_t)?.narrow(3, sf, sh_f)?.contiguous()?;
        }
        Ok(h.add(&shortcut)?)
    }
}

pub struct FlashAudioDecoder {
    c0: usize,
    bottleneck: Bottleneck1d,
    pre_split: DecoderBlock,
    stream: Vec<DecoderBlock>,
    output_conv_w: Tensor,
    output_conv_b: Tensor,
    fft_size: usize,
    hop_size: usize,
    samples_per_latent: usize,
    chunk_frames: usize,
    chunk_overlap: usize,
    ifft: Arc<dyn Fft<f32>>,
    window: Vec<f32>,
    window_sq: Vec<f32>,
    device: Device,
    dtype: DType,
}

impl FlashAudioDecoder {
    pub fn load(comp: &Comp, cfg: &DecoderConfig, dtype: DType) -> R<Self> {
        let device = comp.device();
        let bottleneck = Bottleneck1d::load(comp, "bottleneck_block", dtype)?;
        let pre_split = DecoderBlock::load(comp, "pre_split_block", (1, 1), dtype)?;
        let strides = [
            (2, 2),
            (2, 2),
            (1, 2),
            (1, 2),
            (1, 4),
            (1, 2),
            (1, 2),
        ];
        let mut stream = Vec::with_capacity(strides.len());
        for (i, &st) in strides.iter().enumerate() {
            stream.push(DecoderBlock::load(
                comp,
                &format!("decoder_stream.{i}"),
                st,
                dtype,
            )?);
        }
        let raw_out_w = comp
            .get("output_conv.weight", dtype)?
            .permute(vec![0, 3, 1, 2])?
            .contiguous()?;
        let pad_w = Tensor::zeros(vec![6, raw_out_w.dims()[1], 7, 7], dtype, device)?;
        let output_conv_w = Tensor::cat(&[&raw_out_w, &pad_w], 0)?;
        let raw_out_b = comp.get("output_conv.bias", dtype)?;
        let pad_b = Tensor::zeros(vec![6], dtype, device)?;
        let output_conv_b = Tensor::cat(&[&raw_out_b, &pad_b], 0)?;

        let mut planner = FftPlanner::<f32>::new();
        let ifft = planner.plan_fft_inverse(cfg.fft_size);
        let n_fft = cfg.fft_size;
        let window: Vec<f32> = (0..n_fft)
            .map(|n| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * (n as f32) / (n_fft as f32)).cos())
            .collect();
        let window_sq: Vec<f32> = window.iter().map(|&w| w * w).collect();

        Ok(Self {
            c0: cfg.width,
            bottleneck,
            pre_split,
            stream,
            output_conv_w,
            output_conv_b,
            fft_size: n_fft,
            hop_size: cfg.hop_size,
            samples_per_latent: cfg.samples_per_latent,
            chunk_frames: cfg.chunk_frames,
            chunk_overlap: cfg.chunk_overlap,
            ifft,
            window,
            window_sq,
            device,
            dtype,
        })
    }

    fn run_branch(&self, z: &Tensor) -> R<Tensor> {
        let mut h = z.clone();
        for block in &self.stream {
            h = block.forward(&h)?;
        }
        let out8 = conv2d(
            &h,
            &self.output_conv_w,
            Some(&self.output_conv_b),
            (1, 1),
            (3, 3),
            (1, 1),
        )?;
        Ok(out8.narrow(1, 0, 2)?.contiguous()?)
    }

    fn spec_to_wav(&self, spec: &Tensor, original_length: usize) -> R<Vec<f32>> {
        let d = spec.dims();
        let n_frames = d[2];
        let raw_bins = d[3];
        let n_fft = self.fft_size;
        let hop = self.hop_size;
        let data: Vec<f32> = spec.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
        let plane = n_frames * raw_bins;
        let inv_scale = 1.0f32 / (n_fft as f32);

        let frame_waves: Vec<Vec<f32>> = (0..n_frames)
            .into_par_iter()
            .map(|t| {
                let row_off = t * raw_bins;
                let mut buf = vec![Complex32::new(0.0, 0.0); n_fft];
                for f in 0..raw_bins {
                    let c = Complex32::new(data[row_off + f], data[plane + row_off + f]);
                    buf[f] = c;
                    if f > 0 && f < n_fft / 2 {
                        buf[n_fft - f] = c.conj();
                    }
                }
                self.ifft.process(&mut buf);
                let mut w = Vec::with_capacity(n_fft);
                for n in 0..n_fft {
                    w.push(buf[n].re * inv_scale * self.window[n]);
                }
                w
            })
            .collect();

        let out_len = (n_frames - 1) * hop + n_fft;
        let mut out = vec![0.0f32; out_len];
        let mut weight = vec![0.0f32; out_len];
        for (t, fw) in frame_waves.iter().enumerate() {
            let start = t * hop;
            for n in 0..n_fft {
                out[start + n] += fw[n];
                weight[start + n] += self.window_sq[n];
            }
        }
        let trim = n_fft / 2;
        let mut wav = vec![0.0f32; original_length];
        for i in 0..original_length {
            let idx = trim + i;
            if idx < out_len && weight[idx] > 1e-12 {
                wav[i] = out[idx] / weight[idx];
            }
        }
        Ok(wav)
    }

    pub fn decode_chunk(&self, latent: &Tensor) -> R<Vec<[f32; 2]>> {
        let frames = latent.dims()[0];
        let features = latent
            .transpose(0, 1)?
            .contiguous()?
            .unsqueeze(0)?
            .to_device(self.device)?
            .to_dtype(self.dtype)?;
        let z = self.bottleneck.forward(&features)?;
        let t_out = z.dims()[2];
        let z = z
            .reshape(vec![1, 8 * self.c0, 8, t_out])?
            .permute(vec![0, 1, 3, 2])?
            .contiguous()?;
        let z = self.pre_split.forward(&z)?;
        let z_left = z.narrow(1, 0, 8 * self.c0)?.contiguous()?;
        let z_right = z.narrow(1, 8 * self.c0, 8 * self.c0)?.contiguous()?;
        let z_stereo = Tensor::cat(&[&z_left, &z_right], 0)?;
        let spec_stereo = self.run_branch(&z_stereo)?;
        let spec_l = spec_stereo.narrow(0, 0, 1)?.contiguous()?;
        let spec_r = spec_stereo.narrow(0, 1, 1)?.contiguous()?;
        let orig_len = frames * self.samples_per_latent;
        let wav_l = self.spec_to_wav(&spec_l, orig_len)?;
        let wav_r = self.spec_to_wav(&spec_r, orig_len)?;
        let mut stereo = Vec::with_capacity(orig_len);
        for i in 0..orig_len {
            stereo.push([wav_l[i], wav_r[i]]);
        }
        Ok(stereo)
    }

    pub fn decode(
        &self,
        latent: &Tensor,
        start_sample: usize,
        on_chunk: &mut dyn FnMut(usize, usize) -> bool,
    ) -> R<Vec<[f32; 2]>> {
        let total = latent.dims()[0];
        let spl = self.samples_per_latent;
        if start_sample >= total * spl {
            return Ok(Vec::new());
        }
        let last = total.saturating_sub(self.chunk_frames);
        let step = self.chunk_frames.saturating_sub(self.chunk_overlap).max(1);
        let mut starts = Vec::new();
        let mut s = 0usize;
        while s < last {
            starts.push(s);
            s += step;
        }
        starts.push(last);

        let total_chunks = starts.len();
        let mut out: Vec<[f32; 2]> = Vec::with_capacity(total * spl - start_sample);
        let mut position = start_sample;
        for (idx, &start) in starts.iter().enumerate() {
            if !on_chunk(idx, total_chunks) {
                return Err(FlashError::Cancelled);
            }
            let end = total.min(start + self.chunk_frames);
            let stable_end = if start == last {
                end
            } else {
                end - self.chunk_overlap / 2
            };
            if stable_end * spl <= position {
                continue;
            }
            let chunk_lat = latent.narrow(0, start, end - start)?.contiguous()?;
            let audio = self.decode_chunk(&chunk_lat)?;
            let lo = position - start * spl;
            let hi = (stable_end - start) * spl;
            out.extend_from_slice(&audio[lo..hi]);
            position = stable_end * spl;
        }
        Ok(out)
    }
}
