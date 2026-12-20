use std::path::Path;

use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;

use super::{GenerationConfig, GenerationStats, MusePipeline, PipelineError, StreamSink, VideoPromptInfo};
use crate::config::VisionConfig;
use crate::preprocess::{prepare_image, prepare_video, PreparedImage, PreparedVideo};
use crate::vision::{BundleVisionWeights, VisionTower, VIS_PREFIX};

const VISION_VRAM_RESERVE: usize = 2048 * 1024 * 1024;

fn tower_block_bytes(cfg: &VisionConfig, dtype: DType) -> usize {
    let h = cfg.hidden_size;
    let i = cfg.intermediate_size;
    let per_layer = 4 * h * h + 4 * h + 2 * h * i + i + h + 4 * h;
    per_layer * cfg.num_hidden_layers * dtype.size_in_bits() / 8
}

fn free_vram(device: Device) -> Option<usize> {
    let Device::Cuda(ordinal) = device else {
        return None;
    };
    let (free, _) = synaptix_core::device::cuda::mem_info(ordinal).ok()?;
    let slack = |(reserved, used): (u64, u64)| reserved.saturating_sub(used) as usize;
    let pool = synaptix_core::memory::cuda_pool::cuda_mempool_stats(ordinal)
        .map(slack)
        .unwrap_or(0);
    Some(free + pool)
}

impl MusePipeline {
    pub fn load_vision(&mut self, path: impl AsRef<Path>, dtype: DType) -> Result<bool, PipelineError> {
        let Some(vcfg) = self.config.vision.clone() else {
            return Ok(false);
        };
        let path = path.as_ref();
        let weights = BundleVisionWeights::open(path, self.model.device)
            .map_err(|e| PipelineError::Load(format!("vision: {e}")))?;
        if !weights.has(&format!("{VIS_PREFIX}.ln_pre.weight")) {
            return Ok(false);
        }
        let eps = self.config.rms_norm_eps;
        let device = self.model.device;
        let need = tower_block_bytes(&vcfg, dtype);
        let free = free_vram(device);
        let tower = if free.is_some_and(|f| f < need.saturating_add(VISION_VRAM_RESERVE)) {
            eprintln!(
                "[muse_glimmer] vision-башня {} MB не влезает в {} MB свободной VRAM — \
                 послойная загрузка",
                need / (1024 * 1024),
                free.unwrap_or(0) / (1024 * 1024)
            );
            VisionTower::build_streaming(vcfg, eps, weights, device, dtype)
        } else {
            VisionTower::build(vcfg, eps, &weights, device, dtype)
        }
        .map_err(|e| PipelineError::Load(format!("vision: {e}")))?;
        self.vision = Some(tower);
        Ok(true)
    }

    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    pub fn release_vision(&mut self) {
        if self.vision.take().is_some() {
            if let Device::Cuda(o) = self.model.device {
                let _ = synaptix_core::memory::cuda_pool::hard_trim_all_pools_device(o);
            }
        }
    }

    pub fn encode_image(&self, path: impl AsRef<Path>) -> Result<Tensor, PipelineError> {
        self.encode_image_limited(path, None)
    }

    pub fn encode_image_limited(
        &self,
        path: impl AsRef<Path>,
        max_image_tokens: Option<usize>,
    ) -> Result<Tensor, PipelineError> {
        use synaptix_core::grad::no_grad;
        let tower = self
            .vision
            .as_ref()
            .ok_or_else(|| PipelineError::Model("vision-башня не загружена".into()))?;
        let cfg = match max_image_tokens {
            Some(n) if n > 0 && n < tower.config.max_image_tokens => {
                let mut c = tower.config.clone();
                c.max_image_tokens = n;
                c
            }
            _ => tower.config.clone(),
        };
        let PreparedImage { patches, grid } = prepare_image(path, &cfg, self.model.device)
            .map_err(|e| PipelineError::Load(format!("image: {e}")))?;
        no_grad(|| tower.forward(&patches, grid))
            .map_err(|e| PipelineError::Forward(format!("vision forward: {e}")))
    }

    pub fn encode_video(
        &self,
        path: impl AsRef<Path>,
    ) -> Result<(Tensor, VideoPromptInfo), PipelineError> {
        use synaptix_core::grad::no_grad;
        let tower = self
            .vision
            .as_ref()
            .ok_or_else(|| PipelineError::Model("vision-башня не загружена".into()))?;
        let PreparedVideo { patches, grid, group_timestamps } =
            prepare_video(path, &tower.config, self.model.device)
                .map_err(|e| PipelineError::Load(format!("video: {e}")))?;
        const MAX_PATCHES_PER_CHUNK: usize = 16384;
        let pool = tower.config.video_pool.max(1);
        let frame = grid.h * grid.w;
        let per_chunk = (MAX_PATCHES_PER_CHUNK / frame.max(1)).max(1);
        let mut parts = Vec::new();
        let mut g0 = 0usize;
        while g0 < grid.t {
            let g1 = (g0 + per_chunk).min(grid.t);
            let sub = crate::preprocess::ImageGrid { t: g1 - g0, ..grid };
            let p = patches
                .narrow(0, g0 * frame, (g1 - g0) * frame)
                .and_then(|t| t.contiguous())
                .map_err(|e| PipelineError::Forward(format!("video chunk: {e}")))?;
            let f = no_grad(|| tower.forward_video(&p, sub, pool))
                .map_err(|e| PipelineError::Forward(format!("vision forward: {e}")))?;
            parts.push(f);
            g0 = g1;
        }
        let feats = if parts.len() == 1 {
            parts.pop().unwrap()
        } else {
            let refs: Vec<&Tensor> = parts.iter().collect();
            Tensor::cat(&refs, 0).map_err(|e| PipelineError::Forward(format!("video cat: {e}")))?
        };
        let info = VideoPromptInfo {
            groups: grid.t,
            tokens_per_group: (grid.h / pool) * (grid.w / pool) / tower.config.merge_unit(),
            timestamps: group_timestamps,
        };
        Ok((feats, info))
    }

    pub fn image_token_count(&self, path: impl AsRef<Path>) -> Result<usize, PipelineError> {
        let tower = self
            .vision
            .as_ref()
            .ok_or_else(|| PipelineError::Model("vision-башня не загружена".into()))?;
        let img = synaptix_io::image::png::load_image(path, Device::Cpu)
            .map_err(|e| PipelineError::Load(format!("image: {e}")))?;
        let dims = img.dims();
        let cfg = &tower.config;
        let unit = cfg.patch_size * cfg.merge_size;
        let (nh, nw) = crate::preprocess::smart_resize(dims[1], dims[2], unit, cfg.max_image_tokens);
        Ok((nh / cfg.patch_size) * (nw / cfg.patch_size) / cfg.merge_unit())
    }

    fn embed_with_media_pads(
        &self,
        ids: &[u32],
        media: &[(u32, &Tensor)],
    ) -> Result<Tensor, PipelineError> {
        let device = self.model.device;
        let hidden = self.config.hidden_size;
        let is_pad = |t: u32| media.iter().any(|(p, _)| *p == t);
        let mut cursors = vec![0usize; media.len()];
        let mut segments: Vec<Tensor> = Vec::new();
        let mut i = 0usize;
        while i < ids.len() {
            let tok = ids[i];
            if let Some(slot) = media.iter().position(|(p, _)| *p == tok) {
                let start = i;
                while i < ids.len() && ids[i] == tok {
                    i += 1;
                }
                let run = i - start;
                let feats = media[slot].1;
                let total = feats.dims()[0];
                let cursor = cursors[slot];
                if cursor + run > total {
                    return Err(PipelineError::Forward(format!(
                        "медиа-токенов в промпте больше, чем строк эмбеддингов: {} > {total}",
                        cursor + run
                    )));
                }
                let e = feats
                    .narrow(0, cursor, run)
                    .and_then(|t| t.contiguous())
                    .and_then(|t| t.to_dtype(self.model.dtype))
                    .and_then(|t| t.reshape(vec![1usize, run, hidden]))
                    .map_err(|e| PipelineError::Forward(e.to_string()))?;
                cursors[slot] = cursor + run;
                segments.push(e);
            } else {
                let start = i;
                while i < ids.len() && !is_pad(ids[i]) {
                    i += 1;
                }
                let chunk = Tensor::from_vec(ids[start..i].to_vec(), vec![1usize, i - start], device)
                    .map_err(|e| PipelineError::Forward(e.to_string()))?;
                let e = self
                    .model
                    .embed_ids(&chunk)
                    .map_err(|e| PipelineError::Forward(e.to_string()))?;
                segments.push(e);
            }
        }
        for (slot, (_, feats)) in media.iter().enumerate() {
            let total = feats.dims()[0];
            if cursors[slot] != total {
                return Err(PipelineError::Forward(format!(
                    "vision дал {total} эмбеддингов, а промпт использует {}",
                    cursors[slot]
                )));
            }
        }
        let refs: Vec<&Tensor> = segments.iter().collect();
        Tensor::cat(&refs, 1).map_err(|e| PipelineError::Forward(e.to_string()))
    }

    pub fn generate_with_images(
        &self,
        prompt_ids: &[u32],
        image_embeds: &[Tensor],
        gen_cfg: GenerationConfig,
        sink: &mut dyn StreamSink,
    ) -> Result<(Vec<u32>, GenerationStats), PipelineError> {
        let refs: Vec<&Tensor> = image_embeds.iter().collect();
        let feats = Tensor::cat(&refs, 0).map_err(|e| PipelineError::Forward(e.to_string()))?;
        self.generate_with_mixed_media(prompt_ids, Some(&feats), None, gen_cfg, sink)
    }

    pub fn generate_with_video(
        &self,
        prompt_ids: &[u32],
        video_embeds: &Tensor,
        gen_cfg: GenerationConfig,
        sink: &mut dyn StreamSink,
    ) -> Result<(Vec<u32>, GenerationStats), PipelineError> {
        self.generate_with_mixed_media(prompt_ids, None, Some(video_embeds), gen_cfg, sink)
    }

    pub fn generate_with_mixed_media(
        &self,
        prompt_ids: &[u32],
        image_embeds: Option<&Tensor>,
        video_embeds: Option<&Tensor>,
        gen_cfg: GenerationConfig,
        sink: &mut dyn StreamSink,
    ) -> Result<(Vec<u32>, GenerationStats), PipelineError> {
        let mut media: Vec<(u32, &Tensor)> = Vec::new();
        if let Some(t) = image_embeds {
            let pad = self
                .config
                .image_token_id
                .ok_or_else(|| PipelineError::Model("config.json без image_token_id".into()))?;
            media.push((pad, t));
        }
        if let Some(t) = video_embeds {
            let pad = self
                .config
                .video_token_id
                .ok_or_else(|| PipelineError::Model("config.json без video_token_id".into()))?;
            media.push((pad, t));
        }
        if media.is_empty() {
            return Err(PipelineError::Model("generate_with_mixed_media без медиа".into()));
        }
        self.generate_with_media(prompt_ids, &media, gen_cfg, sink)
    }

    pub fn generate_with_media_pairs(
        &self,
        prompt_ids: &[u32],
        media: &[(u32, &Tensor)],
        gen_cfg: GenerationConfig,
        sink: &mut dyn StreamSink,
    ) -> Result<(Vec<u32>, GenerationStats), PipelineError> {
        self.generate_with_media(prompt_ids, media, gen_cfg, sink)
    }

    fn generate_with_media(
        &self,
        prompt_ids: &[u32],
        media: &[(u32, &Tensor)],
        gen_cfg: GenerationConfig,
        sink: &mut dyn StreamSink,
    ) -> Result<(Vec<u32>, GenerationStats), PipelineError> {
        if prompt_ids.is_empty() {
            return Err(PipelineError::Tokenize("empty prompt".into()));
        }
        let cfg = self.prepare_cfg(gen_cfg.clone());
        let l = self.maybe_prepend_bos(prompt_ids).len();
        let kv_max = cfg.max_seq.unwrap_or(l + cfg.max_new_tokens + 1);
        let mut kv = self
            .model
            .make_kv_cache(1, kv_max)
            .map_err(|e| PipelineError::Forward(e.to_string()))?;
        self.generate_with_media_resume(&mut kv, prompt_ids, media, gen_cfg, sink)
    }

    pub fn generate_with_media_resume(
        &self,
        kv: &mut synaptix_llm_common::KvCache,
        prompt_ids: &[u32],
        media: &[(u32, &Tensor)],
        gen_cfg: GenerationConfig,
        sink: &mut dyn StreamSink,
    ) -> Result<(Vec<u32>, GenerationStats), PipelineError> {
        use synaptix_core::grad::no_grad;

        if prompt_ids.is_empty() {
            return Err(PipelineError::Tokenize("empty prompt".into()));
        }
        if media.is_empty() {
            return Err(PipelineError::Model("generate_with_media без медиа".into()));
        }
        let prompt = self.maybe_prepend_bos(prompt_ids);
        let prompt_ids = prompt.as_slice();
        let cfg = self.prepare_cfg(gen_cfg);
        let device = self.model.device;
        let l = prompt_ids.len();
        if l > kv.max_seq {
            return Err(PipelineError::Forward(format!(
                "промпт {l} ток не влезает в KV-кэш на {} ток",
                kv.max_seq
            )));
        }
        let eos = synaptix_llm_common::generate::eos_set(&cfg);
        let mut sampler = synaptix_llm_common::generate::TokenSampler::new(&cfg, prompt_ids);

        let t0 = std::time::Instant::now();
        let prefix = kv.seq_len.min(l.saturating_sub(1));
        kv.seq_len = prefix;
        let tail_media = media_rows_for(prompt_ids, media, prefix, l - prefix)?;
        let tail_refs: Vec<(u32, &Tensor)> = tail_media.iter().map(|(p, t)| (*p, t)).collect();
        let emb = self.embed_with_media_pads(&prompt_ids[prefix..], &tail_refs)?;
        let chunk = match cfg.prefill_batch {
            0 => 512,
            n => n.min(synaptix_llm_common::model::RING_SLACK),
        };
        let mut off = prefix;
        let mut last_hidden = None;
        while off < l {
            if sink.interrupted() {
                return Err(PipelineError::Forward(synaptix_llm_common::INTERRUPTED.into()));
            }
            let step = chunk.min(l - off);
            let part = emb
                .narrow(1, off - prefix, step)
                .and_then(|t| t.contiguous())
                .map_err(|e| PipelineError::Forward(e.to_string()))?;
            let h = no_grad(|| self.model.forward_from_hidden(&part, kv))
                .map_err(|e| PipelineError::Forward(e.to_string()))?;
            last_hidden = Some(h);
            synaptix_llm_common::prefill_progress::add(step.min(l - off));
            off += step;
        }
        let hidden = last_hidden.ok_or_else(|| PipelineError::Forward("empty prefill".into()))?;
        let mut logits = self
            .model
            .head_at(&hidden, hidden.dims()[1] - 1)
            .map_err(|e| PipelineError::Forward(e.to_string()))?;
        let prefill_ms = t0.elapsed().as_millis();

        let mut out: Vec<u32> = Vec::with_capacity(cfg.max_new_tokens);
        let dec_t0 = std::time::Instant::now();
        if cfg.temperature == 0.0 {
            let first = sampler.sample(&logits).map_err(PipelineError::from)?;
            out.push(first);
            let mut all_ids: Vec<u32> = prompt_ids.to_vec();
            all_ids.push(first);
            if sink.on_token(first) && !eos.contains(&first) {
                self.lookup_loop(kv, &mut all_ids, &mut out, &cfg, &eos, sink)?;
            }
        } else {
            loop {
                let tok = sampler.sample(&logits).map_err(PipelineError::from)?;
                out.push(tok);
                if !sink.on_token(tok) || out.len() >= cfg.max_new_tokens || eos.contains(&tok) {
                    break;
                }
                if kv.seq_len >= kv.max_seq {
                    break;
                }
                let step = Tensor::from_vec(vec![tok], vec![1usize, 1], device)
                    .map_err(|e| PipelineError::Forward(e.to_string()))?;
                logits = no_grad(|| self.model.forward(&step, kv))
                    .map_err(|e| PipelineError::Forward(e.to_string()))?;
            }
        }
        let decode_ms = dec_t0.elapsed().as_millis();
        let new_tokens = out.len();
        Ok((
            out,
            GenerationStats { prompt_tokens: l, new_tokens, prefill_ms, decode_ms },
        ))
    }
}

fn media_rows_for(
    prompt: &[u32],
    media: &[(u32, &Tensor)],
    offset: usize,
    len: usize,
) -> Result<Vec<(u32, Tensor)>, PipelineError> {
    let mut out = Vec::with_capacity(media.len());
    for (pad, feats) in media {
        let before = prompt[..offset].iter().filter(|t| *t == pad).count();
        let inside = prompt[offset..offset + len].iter().filter(|t| *t == pad).count();
        if inside == 0 {
            continue;
        }
        let avail = feats.dims()[0];
        if before + inside > avail {
            return Err(PipelineError::Forward(format!(
                "медиа-токенов в промпте больше, чем строк эмбеддингов: {} > {avail}",
                before + inside
            )));
        }
        let rows = feats
            .narrow(0, before, inside)
            .and_then(|t| t.contiguous())
            .map_err(|e| PipelineError::Forward(format!("медиа: срез строк: {e}")))?;
        out.push((*pad, rows));
    }
    Ok(out)
}
