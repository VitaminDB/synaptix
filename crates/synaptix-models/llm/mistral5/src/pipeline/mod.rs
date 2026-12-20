pub mod mtp;
pub mod session;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use synaptix_core::device::Device;
use synaptix_core::grad::no_grad;
use synaptix_core::tensor::Tensor;
use synaptix_llm_common::expert_mirror as em;
use synaptix_llm_common::generate::{eos_set, GenerationConfig, GenerationStats, StreamSink, TokenSampler, INTERRUPTED};
use synaptix_llm_common::moe::ExpertCache;
use synaptix_llm_common::ModelError;
use synaptix_tokenizer::hf::HfTokenizer;
use synaptix_tokenizer::Tokenizer;

use crate::config::Mistral5Config;
use crate::kern;
use crate::loader::{LoadError, Mistral5Weights};
use crate::model::{Mistral5Model, Mistral5ModelOptions};

pub use session::Mistral5Session;

#[derive(Debug, thiserror::Error)]
pub enum PipelineError {
    #[error("load: {0}")]
    Load(String),
    #[error("tokenize: {0}")]
    Tokenize(String),
    #[error("model: {0}")]
    Model(#[from] ModelError),
}

pub const PREFILL_CHUNK: usize = 4096;
const VRAM_RESERVE: usize = 3 << 30;
const ZC_PREFILL_CACHE: usize = 5 << 29;
const ZC_DECODE_CACHE: usize = 64 << 20;
const ZC_HEADROOM: usize = 1024 << 20;
const MTP_AUTO_MIN_VRAM: usize = 72 << 30;

#[derive(Clone, Debug, Default)]
pub struct Mistral5LoadOptions {
    pub max_seq: Option<usize>,
    pub mtp_depth: Option<usize>,
    pub prefill_chunk: Option<usize>,
    pub model: Mistral5ModelOptions,
}

pub struct Mistral5Pipeline {
    zc: synaptix_llm_common::ZeroCopyMirror,
    pub model: Mistral5Model,
    pub tokenizer: HfTokenizer,
    pub chat_template: Option<String>,
    pub config: Mistral5Config,
    pub path: PathBuf,
    max_seq: usize,
    vision: Option<crate::vision::Mistral5Vision>,
    has_vision_weights: bool,
    pub(crate) mtp_depth: usize,
    prefill_chunk_opt: Option<usize>,
}

impl synaptix_llm_common::MoeZeroCopyModel for Mistral5Pipeline {
    fn zc_mirror(&self) -> &synaptix_llm_common::ZeroCopyMirror {
        &self.zc
    }
}

fn expert_cache(device: Device) -> Option<Arc<ExpertCache>> {
    let Device::Cuda(ord) = device else { return None };
    let bytes = synaptix_core::device::cuda::mem_info(ord).map(|(_, total)| total).unwrap_or(8 << 30);
    Some(ExpertCache::new(device, bytes))
}

fn auto_mtp_depth(device: Device, config_depth: usize) -> usize {
    if config_depth == 0 {
        return 0;
    }
    let Device::Cuda(ord) = device else { return 0 };
    let total = synaptix_core::device::cuda::mem_info(ord).map(|(_, total)| total).unwrap_or(0);
    if total >= MTP_AUTO_MIN_VRAM {
        config_depth
    } else {
        0
    }
}

impl Mistral5Pipeline {
    pub fn load(path: impl AsRef<Path>, device: Device, max_seq: Option<usize>) -> Result<Self, PipelineError> {
        Self::load_with_options(path, device, Mistral5LoadOptions { max_seq, ..Default::default() })
    }

    pub fn load_with_options(path: impl AsRef<Path>, device: Device, opts: Mistral5LoadOptions) -> Result<Self, PipelineError> {
        let path = path.as_ref().to_path_buf();
        let le = |e: LoadError| PipelineError::Load(e.to_string());
        let w = Mistral5Weights::open(&path).map_err(le)?;
        let tokenizer = HfTokenizer::from_bytes(&w.tokenizer_json).map_err(|e| PipelineError::Load(format!("tokenizer.json: {e}")))?;
        let cache = expert_cache(device);
        let stacks = Arc::new(w.expert_stacks());
        let first_moe = w.config.blocks.iter().position(|b| b.ffn == crate::config::Ffn::Moe).unwrap_or(0);
        let lazy = cache.is_some() && em::has_lazy_stacks(&*stacks, first_moe);
        let n_moe = w.config.blocks.iter().filter(|b| b.ffn == crate::config::Ffn::Moe).count();
        let zc_capable = lazy && em::experts_zc_capable(&*stacks);
        let (zc, source) = if lazy {
            let (z, src) = synaptix_llm_common::ZeroCopyMirror::open_arc(stacks, device, "mistral5", n_moe, w.config.moe.experts, 16, zc_capable, zc_capable);
            (z, Some(src))
        } else {
            (synaptix_llm_common::ZeroCopyMirror::empty(device, "mistral5"), None)
        };
        let t0 = Instant::now();
        let guard = synaptix_core::device::cuda::WeightsAllocGuard::for_device(device);
        let chunk = opts.prefill_chunk.filter(|&c| c >= 64).unwrap_or(PREFILL_CHUNK);
        let mut model = no_grad(|| Mistral5Model::build_with_options(&w, device, cache, source, chunk, opts.model))?;
        let requested_mtp = match opts.mtp_depth {
            Some(d) => d.min(w.config.mtp_depth.max(1) * 2),
            None => auto_mtp_depth(device, w.config.mtp_depth),
        };
        let mtp_depth = if requested_mtp > 0 && Mistral5Model::mtp_present(&w) {
            no_grad(|| model.load_mtp(&w))?;
            requested_mtp
        } else {
            0
        };
        drop(guard);
        if let Some(pool) = zc.pool() {
            pool.set_reset_slots_on_reclaim(true);
            model.attach_zc(&pool);
            if let Some(cache) = model.expert_cache() {
                cache.set_ceiling(ZC_PREFILL_CACHE);
            }
        }
        zc.resume();
        if zc.pool().is_none() {
            if let Some(c) = model.expert_cache() {
                c.fit_to_vram(VRAM_RESERVE);
            }
        }
        eprintln!(
            "[mistral5] модель поднята за {:.1} с; эксперты {}{}",
            t0.elapsed().as_secs_f64(),
            if lazy { "из бандла (кэш на карте)" } else { "на карте" },
            if zc.pool().is_some() { ", декод MoE zero-copy" } else { "" }
        );
        if mtp_depth > 0 {
            eprintln!("[mistral5] спекуляция MTP: глубина драфта {mtp_depth}");
        }
        let max_seq = opts.max_seq.unwrap_or(32768).min(w.config.max_positions);
        let has_vision_weights = crate::vision::Mistral5Vision::present(&w);
        Ok(Self {
            zc,
            model,
            tokenizer,
            chat_template: w.chat_template.clone(),
            config: w.config.clone(),
            path,
            max_seq,
            vision: None,
            has_vision_weights,
            mtp_depth,
            prefill_chunk_opt: opts.prefill_chunk.filter(|&c| c >= 64),
        })
    }

    fn prefill_chunk(&self, end: usize) -> usize {
        if let Some(c) = self.prefill_chunk_opt {
            return c;
        }
        match end {
            0..=32768 => PREFILL_CHUNK,
            32769..=65536 => PREFILL_CHUNK / 2,
            _ => PREFILL_CHUNK / 4,
        }
    }

    pub fn placement_probe(&self) -> Option<synaptix_llm_common::placement::PlacementProbe> {
        self.zc.placement()
    }

    pub fn mirror_progress(&self) -> Option<(usize, usize)> {
        self.zc.progress()
    }

    pub fn size_zc_pool(&self) {
        let Some(pool) = self.zc.pool() else { return };
        if pool.slots_per_layer() != 0 {
            return;
        }
        let Device::Cuda(ord) = self.model.device else { return };
        if let Some(cache) = self.model.expert_cache() {
            cache.set_capacity(ZC_DECODE_CACHE.min(cache.ceiling_bytes()));
        }
        let _ = synaptix_core::memory::cuda_pool::hard_trim_all_pools_device(ord);
        let Ok((free, _)) = synaptix_core::device::cuda::mem_info(ord) else { return };
        let c = &self.config;
        let layers = self.model.n_moe().max(1);
        let fallback = (2 * c.moe.latent * c.moe.expert_hidden) * 17 / 32;
        let per_expert = self.zc.progress().map(|(_, total)| total / (layers * c.moe.experts).max(1)).filter(|&b| b > 0).unwrap_or(fallback);
        let slots = (free.saturating_sub(ZC_HEADROOM) / layers / per_expert.max(1)).min(c.moe.experts);
        pool.set_slots_per_layer(slots);
        eprintln!("[mistral5] zero-copy: слотов {slots} на слой ({:.1} ГБ)", (slots * layers * per_expert) as f64 / (1u64 << 30) as f64);
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>, PipelineError> {
        Ok(self.tokenizer.encode(text, false).map_err(|e| PipelineError::Tokenize(e.to_string()))?.ids)
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, PipelineError> {
        self.tokenizer.decode(ids, false).map_err(|e| PipelineError::Tokenize(e.to_string()))
    }

    pub fn eos_ids(&self) -> Vec<u32> {
        vec![2]
    }

    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    pub fn kv_bytes_per_token(&self) -> usize {
        self.model.kv_bytes_per_token()
    }

    pub fn release_device_caches(&self) {
        if let Some(pool) = self.zc.pool() {
            pool.release_all();
        }
        if let Some(cache) = self.model.expert_cache() {
            cache.clear();
        }
        if let Device::Cuda(ord) = self.model.device {
            let _ = synaptix_core::device::cuda::synchronize_all(ord);
            let _ = synaptix_core::device::cuda::trim_activations_pool(ord);
        }
    }

    pub fn has_vision_weights(&self) -> bool {
        self.has_vision_weights
    }

    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    pub fn load_vision(&mut self) -> Result<bool, PipelineError> {
        if self.vision.is_some() {
            return Ok(true);
        }
        if !self.has_vision_weights {
            return Ok(false);
        }
        let w = Mistral5Weights::open(&self.path).map_err(|e| PipelineError::Load(e.to_string()))?;
        let guard = synaptix_core::device::cuda::WeightsAllocGuard::for_device(self.model.device);
        let t0 = Instant::now();
        self.vision = Some(no_grad(|| crate::vision::Mistral5Vision::load(&w, self.model.device))?);
        drop(guard);
        eprintln!("[mistral5] башня зрения поднята за {:.1} с", t0.elapsed().as_secs_f64());
        Ok(true)
    }

    pub fn release_vision(&mut self) {
        if self.vision.take().is_some() {
            if let Device::Cuda(o) = self.model.device {
                let _ = synaptix_core::memory::cuda_pool::hard_trim_all_pools_device(o);
            }
        }
    }

    pub fn encode_image(&self, path: &Path, max_tokens: Option<usize>) -> Result<(Tensor, (usize, usize)), PipelineError> {
        let v = self.vision.as_ref().ok_or_else(|| PipelineError::Load("башня зрения не загружена".into()))?;
        let p = crate::vision::prepare(path, v.config(), max_tokens)?;
        let f = no_grad(|| v.encode(&p))?;
        Ok((f, (p.rows, p.cols)))
    }

    pub fn image_block(&self, rows: usize, cols: usize) -> String {
        let row = format!("{}[IMG_BREAK]", "[IMG]".repeat(cols));
        let mut s = row.repeat(rows);
        if s.ends_with("[IMG_BREAK]") {
            s.truncate(s.len() - "[IMG_BREAK]".len());
            s.push_str("[IMG_END]");
        }
        s
    }

    pub fn new_session(&self, ctx: usize) -> Result<Mistral5Session, PipelineError> {
        Ok(Mistral5Session::new(self.model.make_cache(ctx.max(2))?))
    }

    pub fn grow_session(&self, s: &mut Mistral5Session, ctx: usize) -> Result<(), PipelineError> {
        if ctx > s.cache.max_seq {
            self.model.grow_cache(&mut s.cache, ctx)?;
        }
        Ok(())
    }

    pub fn prefill(&self, s: &mut Mistral5Session, prompt_ids: &[u32], sink: &mut dyn StreamSink) -> Result<(Tensor, usize), PipelineError> {
        self.prefill_media(s, prompt_ids, None, sink).map(|(l, r, _)| (l, r))
    }

    fn prefill_media(&self, s: &mut Mistral5Session, prompt_ids: &[u32], media: Option<(&[f32], &[Option<usize>])>, sink: &mut dyn StreamSink) -> Result<(Tensor, usize, Tensor), PipelineError> {
        if prompt_ids.is_empty() {
            return Err(PipelineError::Tokenize("пустой промпт".into()));
        }
        let reuse = s.reusable(prompt_ids);
        if reuse == 0 {
            if s.cache.seq_len() > 0 {
                self.model.reset_cache(&mut s.cache)?;
            }
            s.images.clear();
            s.snap = None;
        } else if reuse < s.cache.seq_len() {
            let sn = s.snap.as_ref().expect("reusable: префикс короче кэша — только по снимку");
            s.cache.restore(sn)?;
            s.images.retain(|im| im.1 <= reuse);
        }
        let snap_at = s.resume_at.filter(|&a| a > 0 && a <= prompt_ids.len()).unwrap_or_else(|| prompt_ids.len().saturating_sub(16));
        if let Some(pool) = self.zc.pool().filter(|_| prompt_ids.len() - reuse > 1024) {
            pool.release_all();
            if let Some(cache) = self.model.expert_cache() {
                cache.set_capacity(ZC_PREFILL_CACHE.min(cache.ceiling_bytes()));
            }
        }
        let mut hidden = None;
        let mut at = reuse;
        while at < prompt_ids.len() {
            if sink.interrupted() {
                self.model.reset_cache(&mut s.cache)?;
                s.images.clear();
                s.snap = None;
                return Err(PipelineError::Model(ModelError::Forward(INTERRUPTED.into())));
            }
            let mut end = (at + self.prefill_chunk(prompt_ids.len())).min(prompt_ids.len());
            if snap_at > at && end > snap_at {
                end = snap_at;
            }
            let inject: Vec<(usize, usize)> = media
                .map(|(_, rows)| (at..end).filter_map(|p| rows[p].map(|r| (p - at, r))).collect())
                .unwrap_or_default();
            let m = media.map(|(feats, _)| crate::model::Media { feats, inject: &inject });
            let mtp = self.mtp_active();
            let h = no_grad(|| {
                let h = self.model.forward_media(&prompt_ids[at..end], &mut s.cache, if mtp { None } else { Some(1) }, m.as_ref())?;
                if !mtp {
                    return Ok(h);
                }
                let last = end.min(prompt_ids.len() - 1);
                if last > at {
                    let rows = kern::contig(&h.narrow(0, 0, last - at).map_err(kern::fe)?)?;
                    self.model.mtp_forward(&prompt_ids[at + 1..last + 1], &rows, at, &mut s.cache)?;
                }
                kern::contig(&h.narrow(0, end - at - 1, 1).map_err(kern::fe)?)
            });
            let h = match h {
                Ok(h) => h,
                Err(e) => {
                    self.model.reset_cache(&mut s.cache)?;
                    s.images.clear();
                    s.snap = None;
                    return Err(e.into());
                }
            };
            if end == prompt_ids.len() {
                hidden = Some(h);
            }
            at = end;
            if at == snap_at && snap_at > 0 {
                s.snap = Some(s.cache.snapshot()?);
            }
        }
        let hidden = hidden.expect("последний чанк");
        let logits = no_grad(|| self.model.logits(&hidden))?;
        Ok((logits, reuse, hidden))
    }

    pub fn generate_cached_streaming(&self, s: &mut Mistral5Session, prompt_ids: &[u32], cfg: &GenerationConfig, sink: &mut dyn StreamSink) -> Result<(Vec<u32>, GenerationStats, usize), PipelineError> {
        self.generate_inner(s, prompt_ids, None, cfg, sink)
    }

    pub fn generate_cached_media_streaming(&self, s: &mut Mistral5Session, prompt_ids: &[u32], images: &[(&Tensor, u64)], cfg: &GenerationConfig, sink: &mut dyn StreamSink) -> Result<(Vec<u32>, GenerationStats, usize), PipelineError> {
        let v = self.config.vision.as_ref().ok_or_else(|| PipelineError::Tokenize("модель без зрения".into()))?;
        let blocks = image_blocks(prompt_ids, v.image_token_id, v.image_end_token_id);
        let counts: Vec<usize> = images.iter().map(|(t, _)| t.dims()[0]).collect();
        let found: Vec<usize> = blocks.iter().map(|b| b.2).collect();
        if found != counts {
            return Err(PipelineError::Tokenize(format!("в промпте блоки картинок на {found:?} токенов [IMG], признаков {counts:?}")));
        }
        let mut rows = vec![None; prompt_ids.len()];
        let mut k = 0;
        for (p, id) in prompt_ids.iter().enumerate() {
            if *id == v.image_token_id {
                rows[p] = Some(k);
                k += 1;
            }
        }
        let spans: Vec<(usize, usize, u64)> = blocks.iter().zip(images).map(|(b, (_, h))| (b.0, b.1, *h)).collect();
        let reuse = s.reusable(prompt_ids);
        if s.images.iter().filter(|im| im.0 < reuse).any(|im| !spans.contains(im)) {
            s.invalidate();
        }
        let mut feats = Vec::with_capacity(k * self.config.hidden);
        for (t, _) in images {
            let f = t.to_device(Device::Cpu).and_then(|t| t.to_dtype(synaptix_core::dtype::DType::F32)).and_then(|t| t.flatten_all()).and_then(|t| t.to_vec1::<f32>());
            feats.extend(f.map_err(|e| PipelineError::Model(ModelError::Forward(e.to_string())))?);
        }
        let out = self.generate_inner(s, prompt_ids, Some((&feats, &rows)), cfg, sink)?;
        s.images = spans;
        Ok(out)
    }

    fn generate_inner(&self, s: &mut Mistral5Session, prompt_ids: &[u32], media: Option<(&[f32], &[Option<usize>])>, cfg: &GenerationConfig, sink: &mut dyn StreamSink) -> Result<(Vec<u32>, GenerationStats, usize), PipelineError> {
        if s.parked {
            s.unpark_to(self.model.device)?;
        }
        let need = prompt_ids.len() + cfg.max_new_tokens + 1 + self.mtp_depth;
        if need > s.cache.max_seq {
            self.grow_session(s, need.min(self.max_seq.max(need)))?;
        }
        let eos = eos_set(cfg);
        let mut sampler = TokenSampler::new(cfg, prompt_ids);
        let t0 = Instant::now();
        let (logits, reuse, last_h) = self.prefill_media(s, prompt_ids, media, sink)?;
        let prefill_ms = t0.elapsed().as_millis();
        let mut out = Vec::with_capacity(cfg.max_new_tokens);
        if cfg.max_new_tokens == 0 {
            return Ok((out, GenerationStats { prompt_tokens: prompt_ids.len(), new_tokens: 0, prefill_ms, decode_ms: 0 }, reuse));
        }
        self.size_zc_pool();
        let t1 = Instant::now();
        let mut tok = sampler.sample(&logits)?;
        if self.mtp_active() && cfg.constraint.is_none() {
            self.decode_mtp(s, tok, &last_h, &mut sampler, &eos, cfg, sink, &mut out)?;
            let st = GenerationStats { prompt_tokens: prompt_ids.len(), new_tokens: out.len(), prefill_ms, decode_ms: t1.elapsed().as_millis() };
            return Ok((out, st, reuse));
        }
        loop {
            out.push(tok);
            if !sink.on_token(tok) || eos.contains(&tok) || out.len() >= cfg.max_new_tokens || s.cache.seq_len() + 1 >= s.cache.max_seq {
                break;
            }
            let l = no_grad(|| self.model.decode_step_logits(tok, &mut s.cache))?;
            tok = sampler.sample(&l)?;
        }
        let st = GenerationStats { prompt_tokens: prompt_ids.len(), new_tokens: out.len(), prefill_ms, decode_ms: t1.elapsed().as_millis() };
        Ok((out, st, reuse))
    }

    pub fn generate_streaming(&self, prompt_ids: &[u32], cfg: &GenerationConfig, sink: &mut dyn StreamSink) -> Result<(Vec<u32>, GenerationStats), PipelineError> {
        let mut s = self.new_session(prompt_ids.len() + cfg.max_new_tokens + 1)?;
        let (out, st, _) = self.generate_cached_streaming(&mut s, prompt_ids, cfg, sink)?;
        Ok((out, st))
    }
}

fn image_blocks(ids: &[u32], img: u32, end: u32) -> Vec<(usize, usize, usize)> {
    let mut out = Vec::new();
    let mut cur: Option<(usize, usize)> = None;
    for (p, &id) in ids.iter().enumerate() {
        if id == img {
            let c = cur.get_or_insert((p, 0));
            c.1 += 1;
        } else if id == end {
            if let Some((st, n)) = cur.take() {
                out.push((st, p + 1, n));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::image_blocks;

    #[test]
    fn blocks_follow_img_end() {
        let ids = [5, 10, 10, 12, 10, 10, 13, 7, 10, 13, 8];
        assert_eq!(image_blocks(&ids, 10, 13), vec![(1, 7, 4), (8, 10, 1)]);
    }
}
