pub mod noise;
pub mod solver;

use synaptix_core::{device::Device, dtype::DType, tensor::Tensor};
use synaptix_ops::activation::silu;
use synaptix_tokenizer::{hf::HfTokenizer, Tokenizer};

use crate::{
    config::{DitConfig, FlowSampler, Qwen35TowerConfig, LATENT_CHANNELS, WINDOW_FRAMES},
    dit::{noise::seeded_noise, solver::flow_sample},
    loader::Comp,
    prompt::{format_condition, DitCondition},
    qwen35::{layer::Qwen35Layer, linear::Linear, norm::Qwen35RmsNorm, RopeTable},
    FlashError, R,
};

struct TextEncoder {
    embed_tokens: Tensor,
    layers: Vec<Qwen35Layer>,
    norm: Qwen35RmsNorm,
    rope: RopeTable,
    device: Device,
}

impl TextEncoder {
    fn load(comp: &Comp, prefix: &str, cfg: &Qwen35TowerConfig, dtype: DType) -> R<Self> {
        let device = comp.device();
        let embed_tokens = comp.get_on(&format!("{prefix}.embed_tokens.weight"), Device::Cpu, dtype)?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(Qwen35Layer::load(
                comp,
                &format!("{prefix}.transformer.layers.{i}"),
                i,
                cfg,
                false,
                dtype,
            )?);
        }
        let norm = Qwen35RmsNorm::load(comp, &format!("{prefix}.norm.weight"), cfg.rms_norm_eps, dtype)?;
        let rope = RopeTable::new(
            cfg.rotary_dim(),
            cfg.rope_parameters.rope_theta,
            2048,
            device,
            dtype,
        )?;
        Ok(Self {
            embed_tokens,
            layers,
            norm,
            rope,
            device,
        })
    }

    fn encode(&mut self, ids: &[u32]) -> R<Tensor> {
        let len = ids.len();
        self.rope.ensure_len(len)?;
        let ids_i64: Vec<i64> = ids.iter().map(|&i| i as i64).collect();
        let idx = Tensor::from_vec(ids_i64, vec![len], Device::Cpu)?;
        let mut hidden = self
            .embed_tokens
            .index_select(0, &idx)?
            .to_device(self.device)?
            .unsqueeze(0)?;
        for layer in &self.layers {
            hidden = layer.forward_full(&hidden, &self.rope, true, None, None)?;
        }
        self.norm.forward(&hidden)
    }
}

struct TimestepEmbed {
    fc0: Linear,
    fc2: Linear,
    freq_dim: usize,
}

impl TimestepEmbed {
    fn load(comp: &Comp, prefix: &str, dtype: DType) -> R<Self> {
        Ok(Self {
            fc0: Linear::load(comp, &format!("{prefix}.mlp.0"), true, dtype)?,
            fc2: Linear::load(comp, &format!("{prefix}.mlp.2"), true, dtype)?,
            freq_dim: 256,
        })
    }

    fn forward(&self, t: f32, device: Device, dtype: DType) -> R<Tensor> {
        let half = self.freq_dim / 2;
        let log_max = (10000.0f32).ln();
        let mut emb = Vec::with_capacity(self.freq_dim);
        for i in 0..half {
            let freq = (-log_max * (i as f32) / (half as f32)).exp();
            emb.push((t * freq).cos());
        }
        for i in 0..half {
            let freq = (-log_max * (i as f32) / (half as f32)).exp();
            emb.push((t * freq).sin());
        }
        let x = Tensor::from_vec(emb, vec![1, self.freq_dim], device)?.to_dtype(dtype)?;
        let h = silu(&self.fc0.forward(&x)?)?;
        let y = self.fc2.forward(&h)?;
        Ok(y.unsqueeze(0)?)
    }
}

pub struct EncodedCondition {
    pub prompt: Tensor,
    pub lyric: Tensor,
}

pub struct FlashDit {
    tokenizer: HfTokenizer,
    prompt_encoder: TextEncoder,
    lyrics_encoder: TextEncoder,
    target_proj: Linear,
    src_proj: Linear,
    proj_in: Linear,
    proj_out: Linear,
    prompt_proj: Linear,
    lyric_proj: Linear,
    flow_head: Linear,
    t_embed: TimestepEmbed,
    mask_embed: Tensor,
    time_embed: Tensor,
    music_token_embed: Tensor,
    music_token_proj: Linear,
    vocal_null_token: Tensor,
    silence: Tensor,
    layers: Vec<Qwen35Layer>,
    final_norm: Qwen35RmsNorm,
    rope: RopeTable,
    shift: f32,
    device: Device,
    dtype: DType,
}

impl FlashDit {
    pub fn load(
        comp: &Comp,
        cfg: &DitConfig,
        tokenizer_bytes: &[u8],
        dtype: DType,
    ) -> R<Self> {
        let device = comp.device();
        let tokenizer = HfTokenizer::from_bytes(tokenizer_bytes)
            .map_err(|e| FlashError::Load(format!("dit tokenizer: {e}")))?;

        let prompt_encoder = TextEncoder::load(comp, "prompt_encoder", &cfg.text_tower, dtype)?;
        let lyrics_encoder = TextEncoder::load(comp, "lyrics_encoder", &cfg.text_tower, dtype)?;

        let target_proj = Linear::load(comp, "model.target_proj", true, dtype)?;
        let src_proj = Linear::load(comp, "model.src_proj", true, dtype)?;

        let proj_in_w = comp.get("model.proj_in.weight", dtype)?.squeeze(2)?.contiguous()?;
        let proj_in_b = comp.get("model.proj_in.bias", dtype)?;
        let proj_in = Linear::from_dense(proj_in_w, Some(proj_in_b));

        let proj_out_w = comp
            .get("model.proj_out.weight", dtype)?
            .squeeze(2)?
            .transpose(0, 1)?
            .contiguous()?;
        let proj_out_b = comp.get("model.proj_out.bias", dtype)?;
        let proj_out = Linear::from_dense(proj_out_w, Some(proj_out_b));

        let prompt_proj = Linear::load(comp, "model.prompt_proj", true, dtype)?;
        let lyric_proj = Linear::load(comp, "model.lyric_proj", true, dtype)?;
        let flow_head = Linear::load(comp, "model.flow_head", true, dtype)?;
        let t_embed = TimestepEmbed::load(comp, "model.t_embed", dtype)?;

        let mask_embed = comp.get("model.embeddings.mask_embed.weight", dtype)?;
        let time_embed = comp.get("model.embeddings.time_embed.weight", dtype)?;
        let music_token_embed = comp.get("model.embeddings.ace_music_token_embed.weight", dtype)?;
        let music_token_proj =
            Linear::load(comp, "model.embeddings.ace_music_token_proj", false, dtype)?;
        let vocal_null_token = comp.get("model.vocal_ref_encoder.null_token", dtype)?;
        let silence = comp.get("silence_latents", DType::F32)?.squeeze(0)?.contiguous()?;

        let mut layers = Vec::with_capacity(cfg.tower.num_hidden_layers);
        for i in 0..cfg.tower.num_hidden_layers {
            layers.push(Qwen35Layer::load(
                comp,
                &format!("model.transformer.layers.{i}"),
                i,
                &cfg.tower,
                i >= 18,
                dtype,
            )?);
        }
        let final_norm = Qwen35RmsNorm::load(
            comp,
            "model.final_norm.weight",
            cfg.tower.rms_norm_eps,
            dtype,
        )?;
        let rope = RopeTable::new(
            cfg.tower.rotary_dim(),
            cfg.tower.rope_parameters.rope_theta,
            4096,
            device,
            dtype,
        )?;

        Ok(Self {
            tokenizer,
            prompt_encoder,
            lyrics_encoder,
            target_proj,
            src_proj,
            proj_in,
            proj_out,
            prompt_proj,
            lyric_proj,
            flow_head,
            t_embed,
            mask_embed,
            time_embed,
            music_token_embed,
            music_token_proj,
            vocal_null_token,
            silence,
            layers,
            final_norm,
            rope,
            shift: cfg.sampler.shift,
            device,
            dtype,
        })
    }

    pub fn encode_condition(&mut self, cond: &DitCondition) -> R<EncodedCondition> {
        let (prompt_text, lyric_text) = format_condition(cond);
        let mut p_ids = self
            .tokenizer
            .encode(&prompt_text, false)
            .map_err(|e| FlashError::Input(format!("dit prompt encode: {e}")))?
            .ids;
        if p_ids.len() > 512 {
            p_ids.truncate(512);
        }
        let mut l_ids = self
            .tokenizer
            .encode(&lyric_text, false)
            .map_err(|e| FlashError::Input(format!("dit lyric encode: {e}")))?
            .ids;
        if l_ids.len() > 2048 {
            l_ids.truncate(2048);
        }
        let prompt = self.prompt_encoder.encode(&p_ids)?;
        let lyric = self.lyrics_encoder.encode(&l_ids)?;
        Ok(EncodedCondition { prompt, lyric })
    }

    fn forward_step(
        &mut self,
        value: &Tensor,
        source_emb: &Tensor,
        mask_emb: &Tensor,
        time_emb: &Tensor,
        music_h: &Tensor,
        prompt_h: &Tensor,
        lyric_h: &Tensor,
        t: f32,
        reverse_idx: &Tensor,
        audio_start: usize,
    ) -> R<Tensor> {
        let target_emb = self.target_proj.forward(&value.to_dtype(self.dtype)?)?;
        let audio_4d = Tensor::cat(&[&target_emb, source_emb, mask_emb, time_emb], 1)?;
        let audio_h = self.proj_in.forward(&audio_4d)?.add(music_h)?.unsqueeze(0)?;
        let time_h = self.t_embed.forward(t, self.device, self.dtype)?;
        let packed = Tensor::cat(
            &[prompt_h, lyric_h, &self.vocal_null_token, &time_h, &audio_h],
            1,
        )?;
        let total = packed.dims()[1];
        self.rope.ensure_len(total)?;
        let mut hidden = packed;
        for (idx, layer) in self.layers.iter().enumerate() {
            let rev = if idx % 2 == 1 && layer.is_linear() {
                Some(reverse_idx)
            } else {
                None
            };
            hidden = layer.forward_full(&hidden, &self.rope, false, rev, Some(audio_start))?;
        }
        hidden = self.final_norm.forward(&hidden)?;
        let audio_len = value.dims()[0];
        let audio_out = hidden.narrow(1, audio_start, audio_len)?.squeeze(0)?.contiguous()?;
        let depatched = self.proj_out.forward(&audio_out)?;
        Ok(self.flow_head.forward(&depatched)?.to_dtype(DType::F32)?)
    }

    pub fn generate_window(
        &mut self,
        music_tokens: &[u32],
        encoded: &EncodedCondition,
        reference: Option<&Tensor>,
        redo: usize,
        steps: usize,
        sampler: FlowSampler,
        seed: u64,
        full_context: bool,
        on_step: &mut dyn FnMut(usize, usize) -> bool,
    ) -> R<Tensor> {
        let frames = music_tokens.len();
        let ref_len = reference.map(|r| r.dims()[0]).unwrap_or(0);
        if redo > ref_len || ref_len >= frames {
            return Err(FlashError::Input("invalid reference or redo for DiT window".into()));
        }
        let padded = frames + if full_context { frames % 2 } else { 0 };
        let sil_len = self.silence.dims()[0];
        let source = if padded <= sil_len {
            self.silence.narrow(0, 0, padded)?.contiguous()?
        } else {
            let reps = padded.div_ceil(sil_len);
            let refs: Vec<&Tensor> = (0..reps).map(|_| &self.silence).collect();
            Tensor::cat(&refs, 0)?.narrow(0, 0, padded)?.contiguous()?
        };

        let mut codes_i64: Vec<i64> = music_tokens.iter().map(|&c| c as i64).collect();
        while codes_i64.len() < padded {
            codes_i64.push(*codes_i64.last().unwrap_or(&0));
        }
        let codes_t = Tensor::from_vec(codes_i64, vec![padded], self.device)?;

        let rows = if full_context { frames } else { WINDOW_FRAMES };
        let noise_full = seeded_noise(rows, seed, self.device)?;
        let noise = if frames < rows {
            noise_full.narrow(0, 0, frames)?.contiguous()?
        } else {
            noise_full
        };
        let initial = if padded > frames {
            let tail = source.narrow(0, frames, padded - frames)?;
            Tensor::cat(&[&noise, &tail], 0)?
        } else {
            noise.clone()
        };

        let mask_ids: Vec<i64> = (0..padded).map(|i| if i < frames { 1 } else { 0 }).collect();
        let mask_idx = Tensor::from_vec(mask_ids, vec![padded], self.device)?;
        let mask_emb = self.mask_embed.index_select(0, &mask_idx)?;

        let max_time_id = self.time_embed.dims()[0] - 1;
        let time_ids: Vec<i64> = (0..padded)
            .map(|p| {
                if p % 5 == 0 {
                    (p / 5 + 1).min(max_time_id) as i64
                } else {
                    0
                }
            })
            .collect();
        let time_idx = Tensor::from_vec(time_ids, vec![padded], self.device)?;
        let time_emb = self.time_embed.index_select(0, &time_idx)?;

        let source_emb = self.src_proj.forward(&source.to_dtype(self.dtype)?)?;
        let music_raw = self.music_token_embed.index_select(0, &codes_t)?;
        let music_h = self.music_token_proj.forward(&music_raw)?;

        let prompt_h = self.prompt_proj.forward(&encoded.prompt)?;
        let lyric_h = self.lyric_proj.forward(&encoded.lyric)?;
        let audio_start = prompt_h.dims()[1] + lyric_h.dims()[1] + 2;
        let total_len = audio_start + padded;
        let rev_v: Vec<i64> = (0..total_len).rev().map(|i| i as i64).collect();
        let reverse_idx = Tensor::from_vec(rev_v, vec![total_len], self.device)?;

        let locked = ref_len - redo;
        let ref_locked = if locked > 0 {
            Some(reference.unwrap().narrow(0, 0, locked)?.to_dtype(DType::F32)?.contiguous()?)
        } else {
            None
        };
        let noise_locked = if locked > 0 {
            Some(noise.narrow(0, 0, locked)?.contiguous()?)
        } else {
            None
        };
        let source_pad = if padded > frames {
            Some(source.narrow(0, frames, padded - frames)?.contiguous()?)
        } else {
            None
        };

        let nfe = steps + usize::from(sampler == FlowSampler::Ab3);
        let shift = self.shift;
        let mut step_idx = 0usize;
        let result_full = flow_sample(
            sampler,
            &mut |x0, eps, raw_t| {
                if !on_step(step_idx, nfe) {
                    return Err(FlashError::Cancelled);
                }
                step_idx += 1;
                let mut state = x0.mul_scalar(1.0 - raw_t)?.add(&eps.mul_scalar(raw_t)?)?;
                if let (Some(rl), Some(nl)) = (&ref_locked, &noise_locked) {
                    let locked_state = rl.mul_scalar(1.0 - raw_t)?.add(&nl.mul_scalar(raw_t)?)?;
                    let rest = state.narrow(0, locked, padded - locked)?.contiguous()?;
                    state = Tensor::cat(&[&locked_state, &rest], 0)?;
                }
                let value = if let Some(sp) = &source_pad {
                    let head = state.narrow(0, 0, frames)?.contiguous()?;
                    Tensor::cat(&[&head, sp], 0)?
                } else {
                    state
                };
                self.forward_step(
                    &value,
                    &source_emb,
                    &mask_emb,
                    &time_emb,
                    &music_h,
                    &prompt_h,
                    &lyric_h,
                    raw_t,
                    &reverse_idx,
                    audio_start,
                )
            },
            &initial,
            nfe,
            shift,
        )?;

        let mut result = result_full.narrow(0, 0, frames)?.contiguous()?;
        if let Some(ref_t) = reference {
            let ref_f32 = ref_t.to_dtype(DType::F32)?;
            if locked > 0 || redo > 0 {
                let mut parts: Vec<Tensor> = Vec::new();
                if locked > 0 {
                    parts.push(ref_f32.narrow(0, 0, locked)?.contiguous()?);
                }
                if redo > 0 {
                    let r_seg = ref_f32.narrow(0, locked, redo)?.contiguous()?;
                    let g_seg = result.narrow(0, locked, redo)?.contiguous()?;
                    let blend_v: Vec<f32> = if redo == 1 {
                        vec![0.0]
                    } else {
                        (0..redo).map(|i| (i as f32) / ((redo - 1) as f32)).collect()
                    };
                    let w = Tensor::from_vec(blend_v, vec![redo, 1], self.device)?;
                    let one_m_w = w.affine(-1.0, 1.0)?;
                    let blended = r_seg.broadcast_mul(&one_m_w)?.add(&g_seg.broadcast_mul(&w)?)?;
                    parts.push(blended);
                }
                if ref_len < frames {
                    parts.push(result.narrow(0, ref_len, frames - ref_len)?.contiguous()?);
                }
                let refs: Vec<&Tensor> = parts.iter().collect();
                result = Tensor::cat(&refs, 0)?;
            }
        }
        let _ = LATENT_CHANNELS;
        Ok(result)
    }
}
