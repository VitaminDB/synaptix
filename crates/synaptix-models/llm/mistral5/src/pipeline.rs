//! Генерация Mistral 5: токенизатор, сессия, префилл чанками, декод.
//!
//! Рекуррентное состояние GDP на произвольную позицию не откатить, поэтому
//! префикс из кэша берётся целиком (новый промпт продолжает прогнанные
//! токены) либо от точки возврата: на границе `resume_at` от движка (конец
//! истории перед ответом) или за 16 токенов до конца промпта снимается снимок
//! состояний GDP, а KV внимания откатывается укорочением по позиции.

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
use crate::loader::{LoadError, Mistral5Weights};
use crate::kern;
use crate::model::{Mistral5Model, ModelCache};

#[derive(Debug, thiserror::Error)]
pub enum PipelineError {
    #[error("load: {0}")]
    Load(String),
    #[error("tokenize: {0}")]
    Tokenize(String),
    #[error("model: {0}")]
    Model(#[from] ModelError),
}

/// Наибольший чанк префилла (`SYN_MISTRAL5_CHUNK` — свой).
pub const PREFILL_CHUNK: usize = 4096;

fn chunk_override() -> Option<usize> {
    static V: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("SYN_MISTRAL5_CHUNK").ok().and_then(|v| v.parse().ok()).filter(|&c| c >= 64))
}

/// Чанк префилла, который кончается не раньше позиции `end`. Каждый кусок
/// заново прогоняет через карту все эксперты (кэш экспертов на префилле мал),
/// поэтому крупный кусок — меньше проходов: на 14K токенов 4096 против 2048 —
/// 1070 против 790 ток/с. Но оценки индексатора DSA — `[кусок, контекст]` F32,
/// и на длинном контексте кусок меньше.
fn prefill_chunk(end: usize) -> usize {
    if let Some(c) = chunk_override() {
        return c;
    }
    match end {
        0..=32768 => PREFILL_CHUNK,
        32769..=65536 => PREFILL_CHUNK / 2,
        _ => PREFILL_CHUNK / 4,
    }
}
/// Запас VRAM под KV и активации хода.
const VRAM_RESERVE: usize = 3 << 30;
/// Потолок кэша экспертов на префилле при zero-copy.
const ZC_PREFILL_CACHE: usize = 5 << 29;
/// Остаток кэша экспертов на декоде при zero-copy.
const ZC_DECODE_CACHE: usize = 256 << 20;
/// Запас VRAM при раздаче слотов zero-copy.
const ZC_HEADROOM: usize = 1536 << 20;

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
    /// Глубина драфта MTP (0 — без спекуляции).
    mtp_depth: usize,
}

impl synaptix_llm_common::MoeZeroCopyModel for Mistral5Pipeline {
    fn zc_mirror(&self) -> &synaptix_llm_common::ZeroCopyMirror {
        &self.zc
    }
}

pub struct Mistral5Session {
    pub cache: ModelCache,
    resume_at: Option<usize>,
    parked: bool,
    /// Картинки в прогнанных токенах: (начало блока, конец блока, отпечаток).
    images: Vec<(usize, usize, u64)>,
    /// Точка возврата: состояния GDP на `snap.len` токенах `cache.ids`.
    snap: Option<crate::model::GdpSnapshot>,
}

impl Mistral5Session {
    pub fn set_resume_at(&mut self, at: Option<usize>) {
        self.resume_at = at;
    }
    pub fn resume_at(&self) -> Option<usize> {
        self.resume_at
    }
    /// Забыть прогнанные токены: следующий ход считается с нуля.
    pub fn invalidate(&mut self) {
        self.cache.ids.clear();
        self.images.clear();
        self.snap = None;
    }
    pub fn is_parked(&self) -> bool {
        self.parked
    }
    /// Увести состояние в RAM (освободить карту под вложенную генерацию).
    pub fn park_to_host(&mut self) -> Result<usize, PipelineError> {
        if self.parked {
            return Ok(0);
        }
        let n = self.cache.device_bytes();
        self.cache.move_to(Device::Cpu)?;
        self.parked = true;
        Ok(n)
    }
    /// Вернуть состояние на карту.
    pub fn unpark_to(&mut self, device: Device) -> Result<usize, PipelineError> {
        if !self.parked {
            return Ok(0);
        }
        self.cache.move_to(device)?;
        self.parked = false;
        Ok(self.cache.device_bytes())
    }
    pub fn ctx_tokens(&self) -> usize {
        self.cache.max_seq
    }
    pub fn cached_tokens(&self) -> usize {
        self.cache.seq_len()
    }
    pub fn device_bytes(&self) -> usize {
        if self.parked { 0 } else { self.cache.device_bytes() }
    }
    /// Сколько токенов `prompt_ids` можно взять из кэша: весь кэш, если
    /// промпт его продолжает, иначе до точки возврата, если промпт совпадает
    /// с кэшем до неё; иначе 0. Хотя бы один токен остаётся новым.
    pub fn reusable(&self, prompt_ids: &[u32]) -> usize {
        let ids = &self.cache.ids;
        if !ids.is_empty() && ids.len() < prompt_ids.len() && prompt_ids[..ids.len()] == ids[..] {
            return ids.len();
        }
        match &self.snap {
            Some(sn) if sn.len > 0 && sn.len <= ids.len() && sn.len < prompt_ids.len() && prompt_ids[..sn.len] == ids[..sn.len] => sn.len,
            _ => 0,
        }
    }
}

fn expert_cache(device: Device) -> Option<Arc<ExpertCache>> {
    let Device::Cuda(ord) = device else { return None };
    let bytes = synaptix_core::device::cuda::mem_info(ord).map(|(_, total)| total).unwrap_or(8 << 30);
    Some(ExpertCache::new(device, bytes))
}

impl Mistral5Pipeline {
    pub fn load(path: impl AsRef<Path>, device: Device, max_seq: Option<usize>) -> Result<Self, PipelineError> {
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
        let mut model = no_grad(|| Mistral5Model::build(&w, device, cache, source, chunk_override().unwrap_or(PREFILL_CHUNK)))?;
        // MTP: `SYN_MISTRAL5_MTP=0` — выключить, `=N` — своя глубина драфта.
        let mtp_depth = match std::env::var("SYN_MISTRAL5_MTP").ok().and_then(|v| v.trim().parse::<usize>().ok()) {
            Some(d) => d.min(w.config.mtp_depth.max(1) * 2),
            None => w.config.mtp_depth,
        };
        let mtp_depth = if mtp_depth > 0 && Mistral5Model::mtp_present(&w) {
            no_grad(|| model.load_mtp(&w))?;
            mtp_depth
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
        let max_seq = max_seq.unwrap_or(32768).min(w.config.max_positions);
        let has_vision_weights = crate::vision::Mistral5Vision::present(&w);
        Ok(Self { zc, model, tokenizer, chat_template: w.chat_template.clone(), config: w.config.clone(), path, max_seq, vision: None, has_vision_weights, mtp_depth })
    }

    pub fn placement_probe(&self) -> Option<synaptix_llm_common::placement::PlacementProbe> {
        self.zc.placement()
    }

    pub fn mirror_progress(&self) -> Option<(usize, usize)> {
        self.zc.progress()
    }

    /// Раздать слоты zero-copy (на первом декоде): свободная VRAM за вычетом запаса.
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
        let slots = (free.saturating_sub(ZC_HEADROOM + (768 << 20)) / layers / per_expert.max(1)).min(c.moe.experts);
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

    /// Есть ли башня зрения в бандле.
    pub fn has_vision_weights(&self) -> bool {
        self.has_vision_weights
    }

    /// Башня зрения в памяти устройства.
    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    /// Догрузить башню зрения (`Ok(false)` — её нет в бандле).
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

    /// Отпустить башню зрения.
    pub fn release_vision(&mut self) {
        if self.vision.take().is_some() {
            if let Device::Cuda(o) = self.model.device {
                let _ = synaptix_core::memory::cuda_pool::hard_trim_all_pools_device(o);
            }
        }
    }

    /// Признаки картинки `[rows·cols, H]` и её сетка `(rows, cols)`.
    /// `max_tokens` — потолок длины блока в промпте (картинка уменьшается).
    pub fn encode_image(&self, path: &Path, max_tokens: Option<usize>) -> Result<(Tensor, (usize, usize)), PipelineError> {
        let v = self.vision.as_ref().ok_or_else(|| PipelineError::Load("башня зрения не загружена".into()))?;
        let p = crate::vision::prepare(path, v.config(), max_tokens)?;
        let f = no_grad(|| v.encode(&p))?;
        Ok((f, (p.rows, p.cols)))
    }

    /// Блок картинки в тексте промпта: `([IMG]·cols + [IMG_BREAK])·rows`,
    /// последний разрыв — `[IMG_END]`.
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
        Ok(Mistral5Session { cache: self.model.make_cache(ctx.max(2))?, resume_at: None, parked: false, images: Vec::new(), snap: None })
    }

    /// Увеличить ёмкость сессии (KV переносится, состояние GDP сохраняется).
    pub fn grow_session(&self, s: &mut Mistral5Session, ctx: usize) -> Result<(), PipelineError> {
        if ctx > s.cache.max_seq {
            self.model.grow_cache(&mut s.cache, ctx)?;
        }
        Ok(())
    }

    /// Префилл промпта (с продолжением кэша): логиты последней позиции `[1, V]`
    /// F32 и сколько токенов взято из кэша.
    pub fn prefill(&self, s: &mut Mistral5Session, prompt_ids: &[u32], sink: &mut dyn StreamSink) -> Result<(Tensor, usize), PipelineError> {
        self.prefill_media(s, prompt_ids, None, sink).map(|(l, r, _)| (l, r))
    }

    /// [`Self::prefill`] с картинками: `media` — признаки всех картинок `[n, H]`
    /// F32 на хосте и номер строки признаков для каждой позиции `[IMG]`
    /// промпта (`None` у остальных).
    ///
    /// С поднятым слоем MTP он прогоняется по тем же позициям (вход — токен
    /// СЛЕДУЮЩЕЙ позиции и скрытое модели), кроме последней: её следующий
    /// токен ещё не выбран. Третье значение — скрытое модели на последней
    /// позиции (вход первого шага драфта).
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
        // Точка возврата этого хода: граница от движка либо за 16 токенов до
        // конца промпта (шаблон может перерисовать хвост).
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
            let mut end = (at + prefill_chunk(prompt_ids.len())).min(prompt_ids.len());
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
                // MTP по позициям at..min(end, len−1): следующий токен известен.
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

    /// Спекуляция MTP: слой поднят, и глубина драфта не 0.
    fn mtp_active(&self) -> bool {
        self.model.has_mtp() && self.mtp_depth > 0
    }

    /// Драфт глубины `mtp_depth`: первый шаг на позиции `p0` (вход — токен
    /// `next` и скрытое `h`), следующие — от своего же скрытого.
    fn draft(&self, s: &mut Mistral5Session, next: &[u32], h: &Tensor, p0: usize) -> Result<Vec<u32>, PipelineError> {
        let mut out = Vec::with_capacity(self.mtp_depth);
        let hm = no_grad(|| self.model.mtp_forward(next, h, p0, &mut s.cache))?;
        let mut last = kern::contig(&hm.narrow(0, next.len() - 1, 1).map_err(kern::fe)?)?;
        let mut pos = p0 + next.len();
        for j in 0..self.mtp_depth {
            let tok = argmax(&no_grad(|| self.model.logits(&last))?)?;
            out.push(tok);
            if j + 1 == self.mtp_depth || pos + 1 >= s.cache.max_seq {
                break;
            }
            last = no_grad(|| self.model.mtp_forward(&[tok], &last, pos, &mut s.cache))?;
            pos += 1;
        }
        Ok(out)
    }

    pub fn generate_cached_streaming(&self, s: &mut Mistral5Session, prompt_ids: &[u32], cfg: &GenerationConfig, sink: &mut dyn StreamSink) -> Result<(Vec<u32>, GenerationStats, usize), PipelineError> {
        self.generate_inner(s, prompt_ids, None, cfg, sink)
    }

    /// Ход с картинками в сессии. `images` — по порядку блоков картинок в
    /// промпте ([`Self::image_block`]): признаки `[rows·cols, H]` от
    /// [`Self::encode_image`] и отпечаток (по нему префикс из кэша берётся,
    /// только пока картинки в нём те же).
    pub fn generate_cached_media_streaming(&self, s: &mut Mistral5Session, prompt_ids: &[u32], images: &[(&Tensor, u64)], cfg: &GenerationConfig, sink: &mut dyn StreamSink) -> Result<(Vec<u32>, GenerationStats, usize), PipelineError> {
        let v = self.config.vision.as_ref().ok_or_else(|| PipelineError::Tokenize("модель без зрения".into()))?;
        let blocks = image_blocks(prompt_ids, v.image_token_id, v.image_end_token_id);
        let counts: Vec<usize> = images.iter().map(|(t, _)| t.dims()[0]).collect();
        let found: Vec<usize> = blocks.iter().map(|b| b.2).collect();
        if found != counts {
            return Err(PipelineError::Tokenize(format!("в промпте блоки картинок на {found:?} токенов [IMG], признаков {counts:?}")));
        }
        // Номер строки признаков на каждой позиции [IMG].
        let mut rows = vec![None; prompt_ids.len()];
        let mut k = 0;
        for (p, id) in prompt_ids.iter().enumerate() {
            if *id == v.image_token_id {
                rows[p] = Some(k);
                k += 1;
            }
        }
        // Картинки в уже прогнанной части должны совпасть — иначе ход с нуля
        // (состояние GDP назад не откатывается).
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
        // Грамматике нужен каждый токен по очереди — спекуляция только без неё.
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
            let h = no_grad(|| self.model.forward(&[tok], &mut s.cache, Some(1)))?;
            let l = no_grad(|| self.model.logits(&h))?;
            tok = sampler.sample(&l)?;
        }
        let st = GenerationStats { prompt_tokens: prompt_ids.len(), new_tokens: out.len(), prefill_ms, decode_ms: t1.elapsed().as_millis() };
        Ok((out, st, reuse))
    }

    /// Декод со спекуляцией MTP. Круг: драфт `d₁…d_k`, проверка моделью
    /// `[x, d₁…d_k]` одним прогоном, выбор сэмплером по строкам подряд, пока
    /// он совпадает с драфтом (вывод — ровно выборка модели, как без
    /// спекуляции), откат состояний GDP на принятую длину и прогон MTP по
    /// принятым позициям со скрытыми модели.
    #[allow(clippy::too_many_arguments)]
    fn decode_mtp(&self, s: &mut Mistral5Session, first: u32, last_h: &Tensor, sampler: &mut TokenSampler, eos: &std::collections::HashSet<u32>, cfg: &GenerationConfig, sink: &mut dyn StreamSink, out: &mut Vec<u32>) -> Result<(), PipelineError> {
        let mut x = first;
        out.push(x);
        if !sink.on_token(x) || eos.contains(&x) || out.len() >= cfg.max_new_tokens {
            return Ok(());
        }
        let mut n = s.cache.seq_len();
        let mut drafts = self.draft(s, &[x], last_h, n - 1).map_err(|e| PipelineError::Tokenize(format!("драфт: {e}")))?;
        let (mut rounds, mut drafted, mut accepted) = (0usize, 0usize, 0usize);
        'gen: loop {
            let room = s.cache.max_seq.saturating_sub(n + 1);
            drafts.truncate(room.min(cfg.max_new_tokens - out.len()));
            let mut feed = vec![x];
            feed.extend_from_slice(&drafts);
            let (hid, cap) = no_grad(|| self.model.forward_spec(&feed, &mut s.cache)).map_err(|e| PipelineError::Tokenize(format!("проверка: {e}")))?;
            let lg = no_grad(|| self.model.logits(&hid))?;
            let mut new = Vec::with_capacity(feed.len());
            for j in 0..feed.len() {
                let row = kern::contig(&lg.narrow(0, j, 1).map_err(kern::fe)?)?;
                let y = sampler.sample(&row)?;
                new.push(y);
                if j >= drafts.len() || y != drafts[j] {
                    break;
                }
            }
            let keep = new.len();
            rounds += 1;
            drafted += drafts.len();
            accepted += keep - 1;
            self.model.spec_commit(&mut s.cache, cap, keep).map_err(|e| PipelineError::Tokenize(format!("откат: {e}")))?;
            for &y in &new {
                out.push(y);
                if !sink.on_token(y) || eos.contains(&y) || out.len() >= cfg.max_new_tokens {
                    break 'gen;
                }
            }
            if n + keep + 1 >= s.cache.max_seq {
                break;
            }
            let rows = kern::contig(&hid.narrow(0, 0, keep).map_err(kern::fe)?)?;
            drafts = self.draft(s, &new, &rows, n)?;
            n += keep;
            x = *new.last().expect("хотя бы один токен");
        }
        if rounds > 0 && std::env::var_os("MISTRAL5_MTP_STATS").is_some() {
            eprintln!("[mistral5] MTP: кругов {rounds}, принято {accepted} из {drafted} ({:.0} %), {:.2} ток/прогон", 100.0 * accepted as f64 / drafted.max(1) as f64, (accepted + rounds) as f64 / rounds as f64);
        }
        Ok(())
    }

    pub fn generate_streaming(&self, prompt_ids: &[u32], cfg: &GenerationConfig, sink: &mut dyn StreamSink) -> Result<(Vec<u32>, GenerationStats), PipelineError> {
        let mut s = self.new_session(prompt_ids.len() + cfg.max_new_tokens + 1)?;
        let (out, st, _) = self.generate_cached_streaming(&mut s, prompt_ids, cfg, sink)?;
        Ok((out, st))
    }
}

/// Номер наибольшего логита строки `[1, V]`.
fn argmax(logits: &Tensor) -> Result<u32, PipelineError> {
    let v = logits.flatten_all().and_then(|t| t.to_vec1::<f32>()).map_err(|e| PipelineError::Model(kern::fe(e)))?;
    Ok(v.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0 as u32)
}

/// Блоки картинок в промпте: (начало, конец после `[IMG_END]`, число `[IMG]`).
/// Блок начинается первым `[IMG]` после текста и кончается `[IMG_END]`.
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
        // текст, картинка 2×2, текст, картинка 1×1
        let ids = [5, 10, 10, 12, 10, 10, 13, 7, 10, 13, 8];
        assert_eq!(image_blocks(&ids, 10, 13), vec![(1, 7, 4), (8, 10, 1)]);
    }
}
