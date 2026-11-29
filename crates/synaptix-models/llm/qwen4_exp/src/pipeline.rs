use std::path::Path;
use std::time::Instant;

use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::grad::no_grad;
use synaptix_core::precision::PrecisionConfig;
use synaptix_core::tensor::Tensor;
use std::sync::Arc;

use synaptix_llm_common::generate::{GenerationConfig, GenerationStats, StreamSink, TokenSampler};
use synaptix_llm_common::model::RopePositions;
use synaptix_llm_common::moe::{ExpertCache, ExpertCacheStats, ExpertSource};
use synaptix_llm_common::mrope;
use synaptix_llm_common::ModelError;
use synaptix_tokenizer::hf::HfTokenizer;
use synaptix_tokenizer::tokenizer::Tokenizer;

use crate::config::Qwen4ExpConfig;
use crate::loader::Qwen4ExpWeights;
use synaptix_llm_common::expert_mirror as em;
use crate::model::{CacheSnapshot, HeadState, ModelCache, Qwen4ExpModel};
use crate::mtp::{present as mtp_present, MtpCache, MtpHead};

/// Чанк префилла. Чем он крупнее, тем меньше проходов по всей стопке
/// экспертов: любой чанк длиннее сотни токенов задевает почти все 512
/// экспертов слоя, так что стоимость префилла — это число чанков, умноженное
/// на объём экспертов. На промпте в 35k токенов чанк 16384 вместо 8192 срезает
/// подкачку с 290 до 186 ГБ, а префилл с 560 до 718 tok/s.
/// Меняется `SYN_QWEN4EXP_PREFILL_CHUNK`.
pub const DEFAULT_PREFILL_CHUNK: usize = 16384;

/// Вложение одной модальности: id заполнителя, строки эмбеддингов и
/// merged-сетки блоков в порядке появления в промпте. Сетки нужны M-RoPE:
/// без них позиции картинки одномерны.
pub struct MediaInput {
    pub pad: u32,
    pub embeds: Tensor,
    pub grids: Vec<mrope::Grid3>,
}

/// Разметка видео в промпте: сколько групп кадров, сколько токенов на
/// группу и таймкод каждой.
#[derive(Debug, Clone)]
pub struct VideoPromptInfo {
    pub groups: usize,
    pub tokens_per_group: usize,
    pub timestamps: Vec<f32>,
    /// Merged-сетка `(h, w)` одной группы кадров — для M-RoPE.
    pub grid_hw: (usize, usize),
}

impl VideoPromptInfo {
    /// Всего vision-токенов видео.
    pub fn tokens(&self) -> usize {
        self.groups * self.tokens_per_group
    }

    /// Блок промпта как у HF-процессора Qwen3-VL: на каждую группу кадров
    /// `<{t:.1} seconds><|vision_start|><|video_pad|>…<|vision_end|>`.
    /// Таймкод — обычный текст, так модель видит временну́ю шкалу и без
    /// M-RoPE по оси времени.
    pub fn prompt_block(&self) -> String {
        let mut s = String::new();
        for g in 0..self.groups {
            let ts = self.timestamps.get(g).copied().unwrap_or(0.0);
            s.push_str(&format!("<{ts:.1} seconds><|vision_start|>"));
            s.push_str(&"<|video_pad|>".repeat(self.tokens_per_group));
            s.push_str("<|vision_end|>");
        }
        s
    }
}

pub struct Qwen4ExpPipeline {
    /// Пул декода MoE без синхронизации (`SYN_QWEN4EXP_ZC=1`).
    zc_pool: Option<Arc<synaptix_llm_common::moe_zc::ZcPool>>,
    /// Реальный размер одного эксперта в байтах (по стопкам бандла: IQ3_S-128,
    /// NVFP4, MXFP8 и т.д.) — для точного расчёта числа слотов zero-copy.
    zc_expert_bytes: usize,
    /// Pinned-зеркало стопок экспертов в RAM (см. [`em::host_mirror`]).
    /// Первое поле — гард умирает раньше модели, а с ней и mmap-диапазонов,
    /// на которые он ссылается.
    _host_mirror: Option<synaptix_core::device::cuda::OffloadPinCacheGuard>,
    pub model: Qwen4ExpModel,
    pub vision: Option<synaptix_vlm_qwen3::VisionTower>,
    pub config: Qwen4ExpConfig,
    pub chat_template: Option<String>,
    pub mtp: Option<MtpHead>,
    tokenizer: Option<HfTokenizer>,
    max_seq: usize,
    /// Раскладка экспертов для виджетов (читается без замка пайплайна).
    placement: Option<synaptix_llm_common::placement::PlacementProbe>,
    /// Принятые драфты MTP с загрузки.
    spec_counters: Arc<synaptix_llm_common::placement::SpecCounters>,
}

/// Сессия префикс-KV: посчитанный контекст диалога живёт между ходами, и ход
/// дописывает в него только новый хвост промпта.
///
/// Точка возврата стоит на КОНЦЕ ПРОМПТА, а не хода: chat-шаблон
/// перерисовывает реплику ассистента, поэтому сгенерированные токены новому
/// промпту префиксом не являются, а весь промпт прошлого хода — является.
/// Снимок в этой точке снимается тем же механизмом, что откатывает
/// непринятый спекулятивный драфт (`ModelCache::snapshot`/`restore`):
/// рекуррентное состояние GDN и PLE копируются, KV и ключи индексатора
/// откатываются по позиции.
pub struct Qwen4ExpSession {
    cache: ModelCache,
    /// Токены промпта, на конце которого стоит точка возврата (`snap`).
    ids: Vec<u32>,
    /// Все токены, фактически впитанные `cache` после декода (`prompt + out[..absorbed]`).
    /// Если следующий промпт сохраняет реплику ассистента без перерисовки,
    /// кэш продолжается напрямую с этой точки — без отката и без повторного
    /// префилла ответа.
    full_ids: Vec<u32>,
    /// Состояние в точке `ids`. `None` — сессия пустая.
    snap: Option<CacheSnapshot>,
    /// Медиа, вошедшие в кэшированный префикс. Токены заполнителей у двух
    /// разных картинок одинаковы, так что промпт с той же разметкой, но
    /// другим вложением на её месте префиксом считаться не должен.
    media: Vec<MediaSig>,
    /// Где поставить точку возврата этого хода, если не на конце промпта
    /// (см. [`Self::set_resume_at`]). Действует на один ход.
    resume_at: Option<usize>,
}

/// Отпечаток строк медиа-эмбеддингов, попавших в кэшированный префикс.
#[derive(Clone, Debug, PartialEq, Eq)]
struct MediaSig {
    pad: u32,
    rows: usize,
    hash: u64,
}

/// Отпечатки медиа по префиксу `ids`: у каждой модальности берутся ровно те
/// строки, чьи заполнители стоят в `ids`. Хэш по битам f32 — эмбеддинги
/// приходят из кэша башни, так что одна и та же картинка даёт одни и те же
/// байты.
fn media_sigs(inputs: &[MediaInput], ids: &[u32]) -> Result<Vec<MediaSig>, PipelineError> {
    use std::hash::{Hash, Hasher};
    let mut out = Vec::new();
    for m in inputs {
        let rows = ids.iter().filter(|t| **t == m.pad).count().min(m.embeds.dims()[0]);
        if rows == 0 {
            continue;
        }
        let host = m
            .embeds
            .narrow(0, 0, rows)
            .and_then(|t| t.contiguous())
            .and_then(|t| t.to_device(Device::Cpu))
            .and_then(|t| t.to_dtype(DType::F32))
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| PipelineError::Model(format!("медиа: отпечаток эмбеддингов: {e}")))?;
        let mut h = std::collections::hash_map::DefaultHasher::new();
        rows.hash(&mut h);
        for v in &host {
            v.to_bits().hash(&mut h);
        }
        out.push(MediaSig { pad: m.pad, rows, hash: h.finish() });
    }
    Ok(out)
}

impl Qwen4ExpSession {
    /// Можно ли продолжить прямо с живого `cache` после прошлого декода (без
    /// отката на `snap`), переиспользовав и ответ ассистента.
    fn reusable_live(&self, prompt_ids: &[u32]) -> usize {
        let n = self.full_ids.len();
        if n == 0 || n != self.cache.seq_len || prompt_ids.len() <= n {
            return 0;
        }
        if prompt_ids[..n] != self.full_ids[..] {
            return 0;
        }
        n
    }

    fn reusable_snap(&self, prompt_ids: &[u32]) -> usize {
        let n = self.ids.len();
        if n == 0 || self.snap.is_none() || prompt_ids.len() <= n {
            return 0;
        }
        if prompt_ids[..n] != self.ids[..] {
            return 0;
        }
        n
    }

    /// Сколько токенов нового промпта уже посчитано. Ноль — префикс не
    /// совпал (сжали историю, поправили сообщение, сменили системный
    /// prompt): частичное совпадение бесполезно, GDN-состояние на середину
    /// не откатить.
    pub fn reusable(&self, prompt_ids: &[u32]) -> usize {
        let live = self.reusable_live(prompt_ids);
        if live > 0 {
            return live;
        }
        self.reusable_snap(prompt_ids)
    }

    /// То же для промпта с медиа: помимо токенов должны совпасть и строки
    /// вложений, вошедшие в кэшированный префикс. Возвращает `(токенов, живой_кэш)`.
    fn reusable_media_mode(&self, prompt_ids: &[u32], inputs: &[MediaInput]) -> (usize, bool) {
        let live = self.reusable_live(prompt_ids);
        if live > 0 {
            if let Ok(sigs) = media_sigs(inputs, &self.ids) {
                if sigs == self.media {
                    return (live, true);
                }
            }
        }
        let n = self.reusable_snap(prompt_ids);
        if n == 0 {
            return (0, false);
        }
        match media_sigs(inputs, &self.ids) {
            Ok(sigs) if sigs == self.media => (n, false),
            _ => (0, false),
        }
    }

    /// То же для промпта с медиа: помимо токенов должны совпасть и строки
    /// вложений, вошедшие в кэшированный префикс.
    pub fn reusable_media(&self, prompt_ids: &[u32], inputs: &[MediaInput]) -> usize {
        self.reusable_media_mode(prompt_ids, inputs).0
    }

    pub fn ctx_tokens(&self) -> usize {
        self.cache.max_seq
    }

    /// Поставить точку возврата следующего хода после `at` токенов промпта,
    /// а не на его конце. Вызывающий называет конец истории перед
    /// приглашением к ответу (`<|im_start|>assistant\n<think>\n`): дальше
    /// следующий промпт может пойти иначе — прерванный ход в историю не
    /// попадает, и за историей сразу идёт новое сообщение. Граница вне
    /// хвоста, который ход префиллит, не действует.
    pub fn set_resume_at(&mut self, at: Option<usize>) {
        self.resume_at = at;
    }

    /// Граница точки возврата следующего хода (см. [`Self::set_resume_at`]).
    pub fn resume_at(&self) -> Option<usize> {
        self.resume_at
    }

    pub fn cached_tokens(&self) -> usize {
        self.ids.len()
    }

    /// Забыть префикс (смена чата/модели, сжатие истории).
    pub fn invalidate(&mut self) {
        self.ids.clear();
        self.full_ids.clear();
        self.snap = None;
        self.media.clear();
        self.cache.reset();
    }

    /// Переселить кэш сессии в host-RAM и освободить VRAM — на время
    /// вложенной генерации (см. `ModelCache::park_to_host`).
    pub fn park_to_host(&mut self) -> Result<usize, PipelineError> {
        let mut moved = self.cache.park_to_host()?;
        if let Some(snap) = self.snap.as_mut() {
            moved += snap.park_to_host();
        }
        Ok(moved)
    }

    /// Обратный переезд. Снимок GDN device-копий не восстанавливает: их
    /// пересеет из host-векторов первый же `restore`.
    pub fn unpark_to(&mut self, device: Device) -> Result<usize, PipelineError> {
        Ok(self.cache.unpark_to(device)?)
    }

    pub fn is_parked(&self) -> bool {
        self.cache.is_parked()
    }

    /// Сколько VRAM держит сессия прямо сейчас.
    pub fn device_bytes(&self) -> usize {
        self.cache.device_bytes()
            + self.snap.as_ref().map(|s| s.device_bytes()).unwrap_or(0)
    }

    /// Голова сессии на хосте — токены точки возврата и состояние на ней
    /// (см. [`HeadState`]): для парковки на диск и для общей головы разных
    /// ролей. `None` — точки возврата нет или в ней медиа (их строки
    /// голова не несёт).
    pub fn export_head(&self) -> Result<Option<(Vec<u32>, HeadState)>, PipelineError> {
        let Some(snap) = self.snap.as_ref().filter(|_| self.media.is_empty() && !self.ids.is_empty()) else {
            return Ok(None);
        };
        Ok(Some((self.ids.clone(), self.cache.export_head(snap)?)))
    }
}

/// Состояние спекулятивного декода: голова со своим кэшем и хвост потока
/// последних впитанных позиций вместе с токенами, которые голова ещё не
/// видела. Голова обязана пройти по каждой позиции ровно один раз, иначе её
/// собственные позиции разъезжаются с позициями модели.
struct Speculation<'a> {
    head: &'a MtpHead,
    cache: MtpCache,
    /// Накопленные реальные потоки и токены, ещё не скормленные голове MTP
    /// (когда шаг шёл через `SuffixDrafter`, голова откладывается до следующего
    /// вызова, чтобы её позиции не разъезжались с позициями модели).
    pending_streams: Vec<Tensor>,
    pending_tokens: Vec<u32>,
}

impl<'a> Speculation<'a> {
    fn push_real(&mut self, stream: Tensor, tokens: Vec<u32>) {
        if !tokens.is_empty() {
            self.pending_streams.push(stream);
            self.pending_tokens.extend(tokens);
        }
    }

    fn take_pending(&mut self) -> Result<Option<(Tensor, Vec<u32>)>, ModelError> {
        if self.pending_tokens.is_empty() {
            return Ok(None);
        }
        let tokens = std::mem::take(&mut self.pending_tokens);
        let streams = std::mem::take(&mut self.pending_streams);
        let stream = if streams.len() == 1 {
            streams.into_iter().next().expect("один поток")
        } else {
            let refs: Vec<&Tensor> = streams.iter().collect();
            Tensor::cat(&refs, 0).map_err(|e| ModelError::Forward(format!("mtp: cat потоков: {e}")))?
        };
        Ok(Some((stream, tokens)))
    }
}

impl Qwen4ExpPipeline {
    pub fn load(path: impl AsRef<Path>, device: Device, dtype: DType) -> Result<Self, PipelineError> {
        Self::load_with_precision(path, device, PrecisionConfig::dense(dtype), None)
    }

    pub fn load_with_precision(
        path: impl AsRef<Path>,
        device: Device,
        precision: PrecisionConfig,
        max_seq: Option<usize>,
    ) -> Result<Self, PipelineError> {
        let _weights = synaptix_core::device::cuda::WeightsAllocGuard::for_device(device);
        let weights = Arc::new(
            Qwen4ExpWeights::open(path, device, precision.compute)
                .map_err(|e| PipelineError::Load(e.to_string()))?,
        );
        let mut config = weights.config.clone();
        let tokenizer = if weights.tokenizer_json.is_empty() {
            None
        } else {
            Some(
                HfTokenizer::from_bytes(&weights.tokenizer_json)
                    .map_err(|e| PipelineError::Load(format!("tokenizer: {e}")))?,
            )
        };
        let cap = max_seq.unwrap_or(config.max_position_embeddings);
        // MoE считает вход своими под-чанками; если они мельче чанка префилла,
        // каждый под-чанк заново поднимает почти всех экспертов слоя — на
        // длинном промпте это кратный перечит всей стопки.
        config.moe.chunk = config.moe.chunk.max(prefill_chunk());
        let expert_cache = expert_cache_for(&config, device);
        let stacks = weights.expert_stacks().map(Arc::new);
        let lazy = expert_cache.is_some() && stacks.as_deref().is_some_and(|s| em::has_lazy_stacks(s, 0));
        let expert_source: Option<Arc<dyn ExpertSource>> = lazy
            .then(|| Arc::new(em::BundleExperts::new(stacks.clone().expect("lazy"))) as Arc<dyn ExpertSource>);
        let (host_mirror, mirror_budget) =
            match lazy
                .then(|| {
                    let s = &**stacks.as_ref().expect("lazy");
                    // На Blackwell `mirror_ranges` зеркалит NVFP4 в перемешанной
                    // раскладке — её читают напрямую и FP4 Tensor Core `gemv_indexed`
                    // в zero-copy, и групповой GEMM префилла без переупаковки.
                    let ranges = em::mirror_ranges(s, device);
                    em::host_mirror(&ranges, "qwen4_exp")
                })
                .flatten()
            {
                Some((g, b)) => (Some(g), Some(b as u64)),
                None => (None, None),
            };
        let experts_bytes: u64 = stacks.as_deref().map_or(0, |s| s.total_bytes(device));
        let one_blob = stacks.as_deref().is_some_and(|s| if zc_split_on() { em::experts_zc_capable(s) } else { em::experts_one_blob(s) });
        if let Some(cache) = &expert_cache {
            eprintln!(
                "[qwen4_exp] эксперты {}, на карте кэш {:.1} ГБ",
                if lazy { "читаются из бандла по одному" } else { "в системной памяти" },
                cache.capacity_bytes() as f64 / (1 << 30) as f64
            );
        }
        let kv_reserve = model_kv_reserve(&config, cap, precision.kv);
        let mut model = Qwen4ExpModel::build_with_cache(
            &config,
            &*weights,
            device,
            precision.compute,
            precision.mlp_w,
            cap,
            &|layer| weights.ngram_rows(layer),
            expert_cache,
            expert_source,
        )
        .map_err(|e| PipelineError::Model(e.to_string()))?;
        model.set_kv_dtype(precision.kv);
        if model.kv_quantized() {
            eprintln!("[qwen4_exp] KV-кэш квантованный: mxfp8 с масштабом на 32 элемента");
        }
        if let Some(cache) = model.expert_cache() {
            fit_cache_to_vram(cache, &config, device, kv_reserve);
        }
        let chat_template = weights.chat_template.clone();
        // Спекуляция MTP по умолчанию — там, где эксперты в RAM или на карте:
        // на NVFP4 с зеркалом в RAM приёмка 80–91 % (~1.88 ток/прогон) даёт
        // +16–20 % к скорости декода.
        let zc_eligible = zc_on() && lazy && host_mirror.is_some() && one_blob;
        let spec_default = zc_eligible || (lazy && host_mirror.is_some()) || model.expert_cache().is_none();
        let mtp = if speculation_on(spec_default) && mtp_present(&*weights) {
            let cache = model.expert_cache().cloned();
            let source: Option<Arc<dyn ExpertSource>> = (cache.is_some()
                && stacks.as_deref().is_some_and(|s| em::has_lazy_stacks(s, config.num_hidden_layers)))
            .then(|| Arc::new(em::BundleExperts::new(stacks.clone().expect("стопки"))) as Arc<dyn ExpertSource>);
            let head = MtpHead::load(
                &*weights,
                &config,
                device,
                precision.compute,
                precision.mlp_w,
                cache,
                source,
                config.num_hidden_layers,
            )
            .map_err(|e| PipelineError::Load(format!("mtp: {e}")))?;
            eprintln!("[qwen4_exp] спекулятивный декод: голова многотокенного предсказания поднята");
            Some(head)
        } else {
            None
        };
        if let Some(m) = &host_mirror {
            m.resume();
        }
        // Декод MoE без синхронизации: только эксперты из бандла с зеркалом в
        // RAM. Старый кэш нужен лишь префиллу — ужимаем его потолок, место
        // отдадут слотам на первом декоде.
        let zc_expert_bytes: usize = {
            use em::BundleStacks;
            let active_layers = stacks.as_deref().map_or(0, |s| {
                (0..s.expert_layers()).filter(|&l| s.stack_key(l, "gate_up_proj").is_some()).count()
            });
            let total = experts_bytes as usize;
            let m = &config.moe;
            let fallback = (2 * m.moe_intermediate_size * m.hidden_size + m.hidden_size * m.moe_intermediate_size) * 9 / 16;
            if total > 0 && active_layers > 0 && m.num_experts > 0 {
                total / (active_layers * m.num_experts)
            } else {
                fallback
            }
        };
        let zc_pool = if zc_on() && lazy && host_mirror.is_some() && one_blob {
            let pool = synaptix_llm_common::moe_zc::ZcPool::new(device);
            // 16 слотов/слой в zero-copy (CUDA-графы, без синка с CPU)
            // заметно быстрее отката на старый кэш экспертов.
            pool.set_min_slots(16);
            model.attach_zc(&pool);
            if let Some(cache) = model.expert_cache() {
                cache.set_ceiling(zc_prefill_cache_bytes());
            }
            eprintln!("[qwen4_exp] декод MoE без синхронизации (zero-copy): эксперты из закреплённой RAM + слоты VRAM");
            Some(pool)
        } else {
            None
        };
        let mut mtp = mtp;
        if let (Some(pool), Some(head)) = (&zc_pool, mtp.as_mut()) {
            head.attach_zc(pool);
        }
        let placement = model.expert_cache().map(|cache| synaptix_llm_common::placement::PlacementProbe {
            layers: config.num_hidden_layers as u32,
            experts_per_layer: config.moe.num_experts as u32,
            total_bytes: experts_bytes,
            cache: Some(cache.clone()),
            mirror_budget,
            live: None,
        });
        Ok(Self {
            placement,
            spec_counters: Arc::default(),
            zc_pool,
            zc_expert_bytes,
            _host_mirror: host_mirror,
            model,
            vision: None,
            config,
            chat_template,
            mtp,
            tokenizer,
            max_seq: cap,
        })
    }

    /// Зонд раскладки экспертов (кэш на карте, зеркало RAM, бандл) — читается
    /// из другого потока, пока пайплайн занят генерацией.
    pub fn placement_probe(&self) -> Option<synaptix_llm_common::placement::PlacementProbe> {
        self.placement.clone()
    }

    /// Счётчики спекуляции MTP с загрузки (принятые драфты).
    pub fn spec_counters(&self) -> Arc<synaptix_llm_common::placement::SpecCounters> {
        self.spec_counters.clone()
    }

    /// Поднять vision-башню из того же бандла. `false` — компонента нет.
    pub fn load_vision(
        &mut self,
        path: impl AsRef<Path>,
        dtype: DType,
    ) -> Result<bool, PipelineError> {
        let path = path.as_ref();
        if !synaptix_vlm_qwen3::bundle_has_vision(path) {
            return Ok(false);
        }
        let tower = synaptix_vlm_qwen3::load_from_bundle(path, self.model.device, dtype)
            .map_err(|e| PipelineError::Load(format!("vision: {e}")))?;
        self.vision = Some(tower);
        Ok(true)
    }

    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    /// Есть ли в бандле башня — без подъёма весов (читается только заголовок).
    pub fn bundle_has_vision(path: impl AsRef<Path>) -> bool {
        synaptix_vlm_qwen3::bundle_has_vision(path)
    }

    /// Выгружает башню и возвращает её память пулу устройства.
    pub fn release_vision(&mut self) {
        if self.vision.take().is_some() {
            if let Device::Cuda(o) = self.model.device {
                let _ = synaptix_core::memory::cuda_pool::hard_trim_all_pools_device(o);
            }
        }
    }

    /// Лимиты препроцессинга под потолок vision-токенов: один токен после
    /// merge накрывает `size_factor²` пикселей, так что `max_tokens`
    /// пересчитывается в `max_pixels` для `smart_resize`. `None`/0 — дефолт.
    pub fn image_limits(
        &self,
        max_tokens: Option<usize>,
    ) -> Result<synaptix_vlm_qwen3::PreprocessLimits, PipelineError> {
        let tower = self
            .vision
            .as_ref()
            .ok_or_else(|| PipelineError::Model("vision-башня не загружена".into()))?;
        let mut limits = synaptix_vlm_qwen3::PreprocessLimits::default();
        if let Some(n) = max_tokens.filter(|n| *n > 0) {
            let f = tower.config.size_factor();
            limits.max_pixels = limits.max_pixels.min(n * f * f);
            limits.min_pixels = limits.min_pixels.min(limits.max_pixels);
        }
        Ok(limits)
    }

    /// Картинка → строки эмбеддингов `[n, hidden]` и merged-сетка `(h, w)`.
    pub fn encode_image(
        &self,
        path: impl AsRef<Path>,
        limits: synaptix_vlm_qwen3::PreprocessLimits,
    ) -> Result<(Tensor, (usize, usize)), PipelineError> {
        let tower = self
            .vision
            .as_ref()
            .ok_or_else(|| PipelineError::Model("vision-башня не загружена".into()))?;
        let prepared =
            synaptix_vlm_qwen3::prepare_image(path, &tower.config, limits, self.model.device)
                .map_err(|e| PipelineError::Load(format!("image: {e}")))?;
        let merge = tower.config.spatial_merge_size.max(1);
        let grid = (prepared.grid.h / merge, prepared.grid.w / merge);
        let feats = no_grad(|| tower.forward(&prepared.patches, prepared.grid))
            .map_err(|e| PipelineError::Model(format!("vision forward: {e}")))?;
        let feats = feats
            .to_dtype(self.model.compute)
            .map_err(|e| PipelineError::Model(e.to_string()))?;
        Ok((feats, grid))
    }

    /// Видео → строки эмбеддингов `[n, hidden]` и merged-сетка `(t, h, w)`
    /// всего видео одним блоком заполнителей (путь CLI: промпт без таймкодов).
    pub fn encode_video(
        &self,
        path: impl AsRef<Path>,
        limits: synaptix_vlm_qwen3::VideoLimits,
    ) -> Result<(Tensor, mrope::Grid3), PipelineError> {
        let (feats, info) = self.encode_video_limited(path, limits)?;
        let grid =
            mrope::Grid3 { t: info.groups, h: info.grid_hw.0, w: info.grid_hw.1 };
        Ok((feats, grid))
    }

    /// Видео → эмбеддинги и разметка промпта по группам кадров: каждая группа
    /// идёт своим блоком заполнителей с таймкодом, как у HF-процессора
    /// Qwen3-VL (см. [`VideoPromptInfo::prompt_block`]).
    pub fn encode_video_with_info(
        &self,
        path: impl AsRef<Path>,
    ) -> Result<(Tensor, VideoPromptInfo), PipelineError> {
        self.encode_video_limited(path, synaptix_vlm_qwen3::VideoLimits::default())
    }

    /// Кадры группируются по `temporal_patch_size`: группа кадров даёт один
    /// набор патчей и один блок заполнителей в промпте.
    pub fn encode_video_limited(
        &self,
        path: impl AsRef<Path>,
        limits: synaptix_vlm_qwen3::VideoLimits,
    ) -> Result<(Tensor, VideoPromptInfo), PipelineError> {
        let tower = self
            .vision
            .as_ref()
            .ok_or_else(|| PipelineError::Model("vision-башня не загружена".into()))?;
        let synaptix_vlm_qwen3::PreparedVideo { patches, grid, group_timestamps, .. } =
            synaptix_vlm_qwen3::prepare_video(path, &tower.config, limits, self.model.device)
                .map_err(|e| PipelineError::Load(format!("video: {e}")))?;
        let feats = no_grad(|| tower.forward(&patches, grid))
            .map_err(|e| PipelineError::Model(format!("vision forward: {e}")))?;
        let feats = feats
            .to_dtype(self.model.compute)
            .map_err(|e| PipelineError::Model(e.to_string()))?;
        let merge = tower.config.spatial_merge_size.max(1);
        let info = VideoPromptInfo {
            groups: grid.t,
            tokens_per_group: (grid.h * grid.w) / tower.config.merge_unit(),
            timestamps: group_timestamps,
            grid_hw: (grid.h / merge, grid.w / merge),
        };
        Ok((feats, info))
    }

    /// Сколько токенов-заполнителей займёт картинка в промпте.
    pub fn image_token_count(
        &self,
        path: impl AsRef<Path>,
        limits: synaptix_vlm_qwen3::PreprocessLimits,
    ) -> Result<usize, PipelineError> {
        let tower = self
            .vision
            .as_ref()
            .ok_or_else(|| PipelineError::Model("vision-башня не загружена".into()))?;
        let prepared =
            synaptix_vlm_qwen3::prepare_image(path, &tower.config, limits, Device::Cpu)
                .map_err(|e| PipelineError::Load(format!("image: {e}")))?;
        let merge = tower.config.spatial_merge_size.max(1);
        Ok((prepared.grid.h / merge) * (prepared.grid.w / merge))
    }

    pub fn encode(&self, prompt: &str) -> Result<Vec<u32>, PipelineError> {
        let tokenizer = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| PipelineError::Tokenize("бандл без tokenizer.json".into()))?;
        let enc = tokenizer
            .encode(prompt, false)
            .map_err(|e| PipelineError::Tokenize(e.to_string()))?;
        Ok(enc.ids.clone())
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, PipelineError> {
        let tokenizer = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| PipelineError::Tokenize("бандл без tokenizer.json".into()))?;
        tokenizer
            .decode(ids, true)
            .map_err(|e| PipelineError::Tokenize(e.to_string()))
    }

    /// Отдать память карты, которую держат резидентные эксперты. Нужно при
    /// выгрузке модели: кэш живёт в самой модели, но её `Drop` может
    /// задержаться, пока кто-то держит ссылку, а память освободить надо сразу.
    pub fn release_device_caches(&self) {
        if let Some(cache) = self.model.expert_cache() {
            cache.clear();
        }
    }

    fn argmax_and_prob(&self, logits: &Tensor) -> Result<(u32, f32), ModelError> {
        crate::norm::stage("mtp:argmax", || -> Result<(u32, f32), ModelError> {
            let flat = logits.flatten_all().map_err(|e| ModelError::Forward(format!("драфт: {e}")))?;
            let best = flat
                .argmax(0)
                .and_then(|t| t.to_device(Device::Cpu))
                .and_then(|t| t.to_dtype(DType::U32))
                .and_then(|t| t.flatten_all())
                .and_then(|t| t.to_vec1::<u32>())
                .map_err(|e| ModelError::Forward(format!("драфт: {e}")))?;
            let id = best
                .first()
                .copied()
                .ok_or_else(|| ModelError::Forward("драфт: пустой argmax".into()))?;
            // Вероятность top-1 без материализации softmax: 1 / sum(exp(x - max(x))).
            let f32_l = flat.to_dtype(DType::F32).map_err(|e| ModelError::Forward(format!("драфт: {e}")))?;
            let m = f32_l.max_keepdim(0).map_err(|e| ModelError::Forward(format!("драфт: {e}")))?;
            let sum_exp = f32_l
                .broadcast_sub(&m)
                .and_then(|d| d.exp())
                .and_then(|e| e.sum([0usize]))
                .and_then(|s| s.to_device(Device::Cpu))
                .and_then(|s| s.flatten_all())
                .and_then(|s| s.to_vec1::<f32>())
                .map_err(|e| ModelError::Forward(format!("драфт: {e}")))?;
            let p = sum_exp.first().copied().filter(|&s| s > 0.0).map(|s| 1.0 / s).unwrap_or(0.0);
            Ok((id, p))
        })
    }

    /// Авторегрессионная развёртка головы MTP на `1..=max_k` драфтов с порогом
    /// накопленной уверенности. Кэш MTP после развёртки откатывается ровно к
    /// последнему реальному токену, поэтому неверные драфты его не загрязняют.
    fn draft_chain(&self, spec: &mut Speculation<'_>, max_k: usize) -> Result<Vec<u32>, ModelError> {
        let Some((stream_in, tokens_in)) = spec.take_pending()? else {
            return Ok(Vec::new());
        };
        let embeds = self.model.embed_tokens(&tokens_in)?;
        let (hidden0, stream0) = spec
            .head
            .forward_with_stream(&stream_in, &embeds, &mut spec.cache, self.model.rope())?;
        let logits0 = crate::norm::stage("mtp:lm_head", || self.model.lm_head_forward(&last_row(&hidden0)?))?;
        let (d0, p0) = self.argmax_and_prob(&logits0)?;
        let mut drafts = Vec::with_capacity(max_k.max(1));
        drafts.push(d0);
        // На оффлоад-MoE каждый отклонённый драфт стоит ~5.5 промахов × 48 слоёв
        // по PCIe и вытесняет горячие слоты, поэтому 2-й и 3-й драфт выгодны
        // только при высокой уверенности головы MTP.
        if max_k <= 1 || p0 < 0.80 {
            return Ok(drafts);
        }
        // Снимок кэша MTP после реальных токенов (до спекулятивных шагов 1..max_k).
        let snap = spec.cache.snapshot()?;
        let mut cur_stream = last_row(&stream0)?;
        let mut cur_tok = d0;
        let mut cum_p = p0;
        let cap_left = spec.cache.kv.capacity().saturating_sub(spec.cache.seq_len);
        let steps = (max_k - 1).min(cap_left);
        for _ in 0..steps {
            let emb = self.model.embed_tokens(&[cur_tok])?;
            let (h, s_next) = spec
                .head
                .forward_with_stream(&cur_stream, &emb, &mut spec.cache, self.model.rope())?;
            let logits = crate::norm::stage("mtp:lm_head", || self.model.lm_head_forward(&h))?;
            let (di, pi) = self.argmax_and_prob(&logits)?;
            cum_p *= pi;
            if cum_p < 0.65 {
                break;
            }
            drafts.push(di);
            cur_stream = s_next;
            cur_tok = di;
        }
        spec.cache.restore(&snap)?;
        Ok(drafts)
    }

    pub fn expert_cache_stats(&self) -> Option<ExpertCacheStats> {
        self.model.expert_cache_stats()
    }

    pub fn rope_capacity(&self) -> usize {
        self.max_seq
    }

    pub fn kv_bytes_per_token(&self) -> usize {
        let cfg = &self.config;
        let elem = (self.model.compute.size_in_bits() / 8).max(1);
        let qsa_layers = cfg
            .layer_types
            .iter()
            .filter(|t| matches!(t, crate::config::LayerType::Qsa))
            .count();
        let kv = if self.model.kv_quantized() {
            2 * cfg.num_key_value_heads * cfg.head_dim * 33 / 32
        } else {
            2 * cfg.num_key_value_heads * cfg.head_dim * elem
        };
        let indexer = if cfg.indexer.compress_ratio > 0 {
            cfg.indexer.head_dim * elem / cfg.indexer.compress_ratio
        } else {
            0
        };
        qsa_layers * (kv + indexer)
    }

    pub fn kv_fixed_bytes(&self, batch: usize, max_seq: usize) -> usize {
        let cfg = &self.config;
        let elem = 4;
        let linear_layers = cfg
            .layer_types
            .iter()
            .filter(|t| matches!(t, crate::config::LayerType::Linear))
            .count();
        let state = cfg.linear.num_value_heads * cfg.linear.key_head_dim * cfg.linear.value_head_dim * elem;
        let conv = (cfg.linear.conv_kernel - 1) * cfg.linear.conv_dim() * elem;
        batch * (linear_layers * (state + conv) + max_seq * self.kv_bytes_per_token())
    }

    pub fn make_cache(&self, tokens: usize) -> Result<ModelCache, PipelineError> {
        self.model
            .make_cache(tokens.max(1).min(self.max_seq))
            .map_err(PipelineError::from)
    }

    fn prepare(&self, mut cfg: GenerationConfig) -> GenerationConfig {
        if cfg.eos_token_id.is_none() && cfg.eos_token_ids.is_empty() {
            cfg.eos_token_ids = self.config.eos_token_ids.clone();
        }
        // Цена префилла здесь — число чанков, умноженное на объём экспертов:
        // любой чанк длиннее сотни токенов задевает почти все 512 экспертов
        // слоя, поэтому мелкий чанк означает лишний полный прогон весов через
        // шину. Внешнюю настройку (её ставят ради пика VRAM у плотных
        // моделей) поднимаем до своего минимума, но не опускаем ниже неё.
        if let Some(small) = self.small_card_chunk() {
            cfg.prefill_batch = small;
            return cfg;
        }
        let want = prefill_chunk();
        if cfg.prefill_batch < want {
            if cfg.prefill_batch > 0 {
                eprintln!(
                    "[qwen4_exp] чанк префилла поднят с {} до {want}: на мелких чанках \
                     эксперты перечитываются целиком на каждый",
                    cfg.prefill_batch
                );
            }
            cfg.prefill_batch = want;
        }
        cfg
    }

    /// Малая карта: если на старте хода доступно (свободно плюс то, что
    /// держит кэш экспертов) меньше 3,5 ГБ, чанк префилла — 256 токенов.
    /// Учёт активаций здесь грубый (арена экспертов растёт slab'ами по
    /// 256 МБ), поэтому порог — по замерам: на карте 7 ГБ после загрузки
    /// свободно 2,9 ГБ — чанк 512 падает OOM в групповом GEMM экспертов, 256
    /// проходит; при 9 ГБ (4,2 ГБ свободно) проходит и чанк по умолчанию.
    /// `SYN_QWEN4EXP_PREFILL_CHUNK` сильнее.
    fn small_card_chunk(&self) -> Option<usize> {
        if std::env::var("SYN_QWEN4EXP_PREFILL_CHUNK").is_ok() {
            return None;
        }
        let Device::Cuda(ord) = self.model.device else { return None };
        let free = synaptix_core::device::cuda::mem_info(ord).ok()?.0;
        let held = self.model.expert_cache().map(|c| c.used_bytes()).unwrap_or(0);
        (free + held < (7usize << 29)).then(|| {
            eprintln!(
                "[qwen4_exp] малая карта: доступно {:.1} ГБ — чанк префилла 256 токенов",
                (free + held) as f64 / (1u64 << 30) as f64
            );
            256
        })
    }

    pub fn generate(
        &self,
        prompt_ids: &[u32],
        cfg: GenerationConfig,
    ) -> Result<(Vec<u32>, GenerationStats), PipelineError> {
        self.generate_streaming(prompt_ids, cfg, &mut |_: u32| true)
    }

    pub fn generate_text(&self, prompt: &str, cfg: GenerationConfig) -> Result<String, PipelineError> {
        let ids = self.encode(prompt)?;
        let (out, _) = self.generate(&ids, cfg)?;
        self.decode(&out)
    }

    pub fn generate_streaming(
        &self,
        prompt_ids: &[u32],
        cfg: GenerationConfig,
        sink: &mut dyn StreamSink,
    ) -> Result<(Vec<u32>, GenerationStats), PipelineError> {
        self.generate_media_streaming(prompt_ids, &[], cfg, sink)
    }

    /// Таблицы cos/sin M-RoPE на промпт и на `tail` позиций после него.
    /// Хвост нужен декоду: у токенов картинки позиции трёхмерны, поэтому
    /// после блока счётчик позиций отстаёт от индекса токена, и брать их
    /// приходится по той же таблице — в том числе индексатору, который
    /// поворачивает ключи блоков по индексу их первого токена.
    ///
    /// `None` — позиции одномерные: конфиг без `mrope_section`, промпт без
    /// медиа, у вложения нет сеток либо `SYN_QWEN4EXP_MROPE=0`.
    fn mrope_tables(
        &self,
        prompt_ids: &[u32],
        inputs: &[MediaInput],
        tail: usize,
    ) -> Result<Option<(Tensor, Tensor)>, PipelineError> {
        let Some(section) = self.config.rope.mrope_section else {
            return Ok(None);
        };
        if inputs.is_empty() || !mrope_on() || inputs.iter().any(|m| m.grids.is_empty()) {
            return Ok(None);
        }
        let runs: Vec<mrope::MediaRuns> = inputs
            .iter()
            .map(|m| mrope::MediaRuns { pad: m.pad, grids: &m.grids })
            .collect();
        let mut positions = mrope::positions_3d(prompt_ids, &runs)
            .map_err(|e| PipelineError::Model(format!("mrope: {e}")))?;
        let next = positions.max_pos + 1;
        positions.pos.extend((0..tail as u32).map(|k| [next + k, next + k, next + k]));
        let inv = self.config.rope.inv_freqs();
        let (cos, sin) = mrope::rope_tables(
            &positions.pos,
            &inv,
            &section,
            self.config.rope.mrope_interleaved,
        );
        let rows = positions.pos.len();
        let half = inv.len();
        let device = self.model.device;
        let make = |v: Vec<f32>| {
            Tensor::from_vec(v, vec![rows, half], device)
                .map_err(|e| PipelineError::Model(e.to_string()))
        };
        Ok(Some((make(cos)?, make(sin)?)))
    }

    /// Пустая сессия префикс-KV на `ctx_tokens` токенов контекста.
    pub fn new_session(&self, ctx_tokens: usize) -> Result<Qwen4ExpSession, PipelineError> {
        Ok(Qwen4ExpSession {
            cache: self.make_cache(ctx_tokens)?,
            ids: Vec::new(),
            full_ids: Vec::new(),
            snap: None,
            media: Vec::new(),
            resume_at: None,
        })
    }

    /// Сессия на `ctx_tokens` токенов, чья точка возврата — голова `head`
    /// с токенами `ids` (см. [`Qwen4ExpSession::export_head`]): ход с этой
    /// головой посчитает только свой хвост. Ошибка — голова от другой модели
    /// или настроек KV.
    pub fn import_head(&self, ids: &[u32], head: &HeadState, ctx_tokens: usize) -> Result<Qwen4ExpSession, PipelineError> {
        if ids.len() != head.seq_len() {
            return Err(PipelineError::Model(format!("голова сессии: {} токенов при состоянии на {}", ids.len(), head.seq_len())));
        }
        let mut s = self.new_session(ctx_tokens.max(head.seq_len() + 1))?;
        let snap = s.cache.import_head(head)?;
        s.ids = ids.to_vec();
        s.snap = Some(snap);
        Ok(s)
    }

    /// Расширить кэш сессии до `ctx_tokens` (не выше окна модели), сохранив
    /// посчитанный префикс и точку возврата. Ошибка — памяти на рост не
    /// нашлось; сессия при этом остаётся прежней и годной.
    pub fn grow_session(&self, session: &mut Qwen4ExpSession, ctx_tokens: usize) -> Result<(), PipelineError> {
        Ok(session.cache.grow(ctx_tokens.min(self.max_seq))?)
    }

    /// Как [`Self::generate_streaming`], но с префикс-KV: всё, что уже лежит
    /// в `session`, не считается заново. Возвращает, сколько токенов промпта
    /// удалось переиспользовать.
    pub fn generate_cached_streaming(
        &self,
        session: &mut Qwen4ExpSession,
        prompt_ids: &[u32],
        cfg: GenerationConfig,
        sink: &mut dyn StreamSink,
    ) -> Result<(Vec<u32>, GenerationStats, usize), PipelineError> {
        self.run_stream(prompt_ids, &[], cfg, sink, Some(session))
    }

    /// Как [`Self::generate_cached_streaming`], но с медиа-вложениями:
    /// строки заполнителей, посчитанные прошлым ходом, живут в кэше вместе
    /// с остальным префиксом — префиллится только хвост.
    pub fn generate_cached_media_streaming(
        &self,
        session: &mut Qwen4ExpSession,
        prompt_ids: &[u32],
        inputs: &[MediaInput],
        cfg: GenerationConfig,
        sink: &mut dyn StreamSink,
    ) -> Result<(Vec<u32>, GenerationStats, usize), PipelineError> {
        self.run_stream(prompt_ids, inputs, cfg, sink, Some(session))
    }

    /// Генерация с медиа-вложениями: `media` — пары «id заполнителя → строки
    /// эмбеддингов», строки расходуются по порядку появления заполнителя.
    pub fn generate_media_streaming(
        &self,
        prompt_ids: &[u32],
        inputs: &[MediaInput],
        cfg: GenerationConfig,
        sink: &mut dyn StreamSink,
    ) -> Result<(Vec<u32>, GenerationStats), PipelineError> {
        self.run_stream(prompt_ids, inputs, cfg, sink, None)
            .map(|(out, stats, _)| (out, stats))
    }

    /// Общее тело генерации. `session` задан — ход идёт по префикс-KV:
    /// префиллится только хвост промпта, а на его конце снимается новая
    /// точка возврата.
    fn run_stream(
        &self,
        prompt_ids: &[u32],
        inputs: &[MediaInput],
        cfg: GenerationConfig,
        sink: &mut dyn StreamSink,
        mut session: Option<&mut Qwen4ExpSession>,
    ) -> Result<(Vec<u32>, GenerationStats, usize), PipelineError> {
        if prompt_ids.is_empty() {
            return Err(PipelineError::Tokenize("пустой промпт".into()));
        }
        if let Some(g) = &self._host_mirror {
            em::host_mirror_top_up(g, "qwen4_exp");
        }
        let media: Vec<(u32, Tensor)> =
            inputs.iter().map(|m| (m.pad, m.embeds.clone())).collect();
        let media = media.as_slice();
        // Слоты zero-copy отдаём ДО выбора чанка префилла (`prepare` смотрит
        // на свободную VRAM): иначе длинный префилл шёл чанком 256 — втрое
        // дольше. Свежих токенов — сверх префикса, живущего в сессии.
        let reuse_peek = session.as_deref().map(|s| s.reusable_media(prompt_ids, inputs)).unwrap_or(0);
        self.zc_release_for_prefill(prompt_ids.len().saturating_sub(reuse_peek));
        let cfg = self.prepare(cfg);
        let budget = prompt_ids.len() + cfg.max_new_tokens;
        if budget > self.max_seq {
            return Err(PipelineError::Model(format!(
                "промпт {} + {} новых токенов больше окна {}",
                prompt_ids.len(),
                cfg.max_new_tokens,
                self.max_seq
            )));
        }
        let tables = self.mrope_tables(prompt_ids, inputs, cfg.max_new_tokens + 8)?;
        let pos = match &tables {
            Some((cos, sin)) => RopePositions::Tables { cos, sin },
            None => RopePositions::Sequential,
        };
        let (prefill_pos, decode_pos) = (pos, pos);

        // Кэш хода: свой одноразовый или тот, что живёт в сессии между
        // ходами. Медиа-промпт сессию не выключает: состояние заполнителей
        // лежит в кэше как у любых токенов, а подмену вложения при тех же
        // токенах ловит отпечаток строк (`reusable_media`).
        if let Some(s) = session.as_deref_mut() {
            // Ход не влезает в кэш сессии — доращиваем его, префикс
            // остаётся; не вышло (нет памяти) — пересоздаём заново.
            if budget > s.cache.max_seq && self.grow_session(s, budget).is_err() {
                s.cache = self.make_cache(budget)?;
                s.ids.clear();
                s.full_ids.clear();
                s.snap = None;
                s.media.clear();
            }
        }
        let (reuse, live_reuse) = session
            .as_deref()
            .map(|s| s.reusable_media_mode(prompt_ids, inputs))
            .unwrap_or((0, false));
        // Граница точки возврата внутри хвоста, который предстоит посчитать.
        let resume = session.as_deref_mut().and_then(|s| s.resume_at.take());
        let split = resume.filter(|&at| at > reuse && at < prompt_ids.len());
        // Граница, на которой точка уже стоит (голова роли или чата взята из
        // кэша, считается только хвост), оставляет её как есть: иначе снимок
        // уехал бы на конец этого промпта, и следующий ход с той же головой,
        // но другим хвостом ушёл бы в полный префилл.
        let keep = split.is_none()
            && resume.is_some_and(|at| {
                at <= reuse
                    && session.as_deref().is_some_and(|s| s.snap.is_some() && s.ids.len() == at && prompt_ids.get(..at) == Some(&s.ids[..]))
            });
        // Флаг снимаем заранее: дальше `session` занята заимствованием кэша.
        let want_session = session.is_some();
        let mut owned_cache;
        let cache: &mut ModelCache = match session.as_deref_mut() {
            Some(s) => {
                if live_reuse {
                    // Кэш уже стоит точно на конце `full_ids` — откат не нужен.
                } else {
                    match (reuse > 0).then(|| s.snap.as_ref()).flatten() {
                        Some(snap) => s.cache.restore(snap).map_err(PipelineError::from)?,
                        None => s.cache.reset(),
                    }
                }
                &mut s.cache
            }
            None => {
                owned_cache = self.make_cache(budget)?;
                &mut owned_cache
            }
        };
        let mut sampler = TokenSampler::new(&cfg, prompt_ids);
        let eos: Vec<u32> = if cfg.eos_token_ids.is_empty() {
            cfg.eos_token_id.into_iter().collect()
        } else {
            cfg.eos_token_ids.clone()
        };

        // Префилл обходит почти всю стопку экспертов: пусть поднятое им живёт
        // отдельно и уходит по окончании, а прогретое прошлым ходом остаётся —
        // декоду оно и пригодится. И ужимаем кэш ПОД длину промпта: активации
        // префилла считаются после экспертов, и ловить на них OOM дороже, чем
        // подкачать пару сотен экспертов заново.
        // Промпт длиннее чанка выгоднее считать слой за слоем: эксперты слоя
        // тогда поднимаются на карту один раз на весь промпт, а не на каждый
        // чанк. Цена — поток всех токенов в памяти, поэтому короткие промпты
        // идут прежним путём.
        // Хвост промпта: всё до `reuse` уже посчитано прошлым ходом и лежит
        // в кэше сессии. Позиции при этом абсолютные — `cache.seq_len`
        // указывает на границу.
        let fresh = &prompt_ids[reuse..];
        self.zc_release_for_prefill(fresh.len());
        let by_layers = fresh.len() > cfg.prefill_batch
            && self.model.expert_cache().is_some()
            && layer_major();
        // Чанк послойного прохода — по свободной VRAM: поток всех токенов
        // уже заказан, и если под активации чанка 16k места не остаётся,
        // чанк уменьшается, а не кэш экспертов ужимается ниже слоя.
        let chunk = if by_layers {
            layer_major_chunk(&self.config, self.model.device, cfg.prefill_batch, fresh.len())
        } else {
            cfg.prefill_batch
        };
        if let Some(cache) = self.model.expert_cache() {
            // Послойный префилл держит поток всех токенов хвоста; если его не
            // учесть, аллокатор упрётся в OOM посреди слоя и `reclaim` ужмёт
            // кэш до минимума — дальше каждый чанк перечитывает всю стопку.
            let stream_tokens = if by_layers { fresh.len() } else { 0 };
            cache.fit_to_vram(activation_reserve_prefill(
                &self.config,
                fresh.len().min(chunk),
                stream_tokens,
            ));
            cache.set_scratch_mode(true);
        }
        let prefill_start = Instant::now();
        let want_stream = self.mtp.is_some();
        let mut tail_stream: Option<Tensor> = None;
        let mut chunk = chunk;
        // Точка возврата для следующего хода — до декода. Если вызывающий
        // назвал границу внутри хвоста (конец истории перед приглашением к
        // ответу), префилл идёт двумя отрезками и снимок ставится между
        // ними: следующий промпт может разойтись с этим сразу за историей
        // (прерванный ход в промпт не попал, вместо ответа модели — новое
        // сообщение), а снимок на самом конце тогда был бы бесполезен и
        // ход ушёл бы в полный префилл.
        let mut boundary = None;
        let mut logits = match split {
            Some(at) => {
                self.prefill_span(prompt_ids, media, cache, reuse..at, by_layers, &mut chunk, &cfg, prefill_pos, sink, None)?;
                boundary = Some(cache.snapshot().map_err(PipelineError::from)?);
                let rest = want_stream.then_some(&mut tail_stream);
                self.prefill_span(prompt_ids, media, cache, at..prompt_ids.len(), by_layers, &mut chunk, &cfg, prefill_pos, sink, rest)?
            }
            None => {
                let rest = want_stream.then_some(&mut tail_stream);
                self.prefill_span(prompt_ids, media, cache, reuse..prompt_ids.len(), by_layers, &mut chunk, &cfg, prefill_pos, sink, rest)?
            }
        };
        if want_session && boundary.is_none() && !keep {
            boundary = Some(cache.snapshot().map_err(PipelineError::from)?);
        }
        let prefill_ms = prefill_start.elapsed().as_millis();
        if let Some(cache) = self.model.expert_cache() {
            cache.set_scratch_mode(false);
            cache.clear_scratch();
            // Пул активаций после длинного префилла держит гигабайты слабины,
            // и `fit_to_vram` видел бы их как занятые: после 80k кэш замирал
            // на 5 ГБ при потолке 12. Отдаём слабину драйверу до подгонки.
            if let Device::Cuda(ord) = self.model.device {
                let _ = synaptix_core::device::cuda::synchronize_all(ord);
                let _ = synaptix_core::device::cuda::trim_activations_pool(ord);
            }
            // Пик хода позади: декод считает по горстке токенов, и кэшу можно
            // вернуться к потолку — на нём и держится скорость генерации.
            cache.fit_to_vram(decode_reserve(&self.config));
        }
        self.compact_session_vram(cache);
        self.size_zc_pool();

        let decode_start = Instant::now();
        let mut out = Vec::with_capacity(cfg.max_new_tokens);
        // Голова MTP начинает со своей позиции 0 и впитывает только
        // сгенерированные токены (`<= max_new_tokens`), а не весь промпт.
        let mtp_cap = (cfg.max_new_tokens + 32).min(self.max_seq);
        let mut spec = match (self.mtp.as_ref().filter(|_| cfg.constraint.is_none()), tail_stream) {
            (Some(head), Some(stream)) => Some(Speculation {
                head,
                cache: head
                    .make_cache(
                        &self.config,
                        mtp_cap,
                        self.model.device,
                        self.model.compute,
                        self.model.kv_quantized(),
                    )
                    .map_err(PipelineError::from)?,
                pending_streams: vec![stream],
                pending_tokens: Vec::new(),
            }),
            _ => None,
        };
        let mut suffix = crate::suffix_draft::SuffixDrafter::from_prompt(prompt_ids);
        let mut drafted = 0usize;
        let mut accepted = 0usize;
        let mut suffix_hits = 0usize;
        let mut runs = 0usize;
        // Скользящая доля принятия драфтов: при sampling (temp > 0) на творческом
        // тексте принятие падает до ~45–60 % — сужаем окно MTP до 1 драфта (T=2),
        // чтобы не платить 4× MoE за отклонённые 3-токенные пачки; на коде/JSON/greedy
        // (>= 70 %) держим полное окно T∈{2, 4}.
        let mut accept_ema = if cfg.temperature > 0.05 { 0.60f32 } else { 0.85f32 };

        let mut token = sampler.sample(&logits)?;
        if let Some(s) = spec.as_mut() {
            s.pending_tokens.push(token);
        }
        'decode: loop {
            out.push(token);
            suffix.push(token);
            if !sink.on_token(token) || eos.contains(&token) || out.len() >= cfg.max_new_tokens {
                break;
            }
            if cache.seq_len >= self.max_seq {
                break;
            }
            let room_seq = self.max_seq.saturating_sub(cache.seq_len);
            let room_new = cfg.max_new_tokens.saturating_sub(out.len());
            let max_k = room_seq.saturating_sub(1).min(room_new).min(7);
            if let Some(s) = spec.as_ref() {
                if s.cache.seq_len + s.pending_tokens.len() + 8 > s.cache.kv.capacity() {
                    spec = None;
                }
            }

            let drafts: Vec<u32> = if cfg.constraint.is_none() && max_k >= 1 {
                let (mut s_drafts, m_len) = suffix.propose(max_k.min(3));
                // Суффикс-драфтер (бесплатный lookup по контексту) берём только при
                // длинном совпадении (>= 6 токенов, ~93 % принятия), чтобы не платить
                // PCIe-промахи за отклонённые токены.
                let use_suffix = (s_drafts.len() >= 2 && m_len >= 6)
                    || (spec.is_none() && !s_drafts.is_empty());
                if use_suffix {
                    if s_drafts.len() >= 3 {
                        s_drafts.truncate(3);
                    } else {
                        s_drafts.truncate(1);
                    }
                    suffix_hits += 1;
                    s_drafts
                } else if let Some(spec) = spec.as_mut() {
                    let mtp_k = if accept_ema >= 0.70 { max_k.min(3) } else { max_k.min(1) };
                    let mut d = crate::norm::stage("spec:draft", || no_grad(|| self.draft_chain(spec, mtp_k)))?;
                    if d.len() == 2 {
                        d.truncate(1);
                    }
                    d
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            };

            if drafts.is_empty() {
                runs += 1;
                logits = no_grad(|| self.model.forward_last_pos(&[token], cache, decode_pos))?;
                token = sampler.sample(&logits)?;
                continue;
            }

            let mut verify_tokens = Vec::with_capacity(1 + drafts.len());
            verify_tokens.push(token);
            verify_tokens.extend_from_slice(&drafts);
            let t_len = verify_tokens.len();

            drafted += drafts.len();
            runs += 1;
            let (hidden, stream, snaps) = crate::norm::stage("spec:pair", || {
                no_grad(|| self.model.forward_spec(&verify_tokens, cache, decode_pos))
            })?;
            let logits_all = crate::norm::stage("spec:head1", || -> Result<Tensor, PipelineError> {
                Ok(no_grad(|| self.model.lm_head_forward(&hidden))?)
            })?;

            let mut mismatch: Option<(usize, u32)> = None;
            for (i, &d) in drafts.iter().enumerate() {
                let next_i = sampler.sample(&row(&logits_all, i)?)?;
                if next_i == d {
                    accepted += 1;
                    accept_ema = 0.85 * accept_ema + 0.15;
                    out.push(next_i);
                    suffix.push(next_i);
                    if !sink.on_token(next_i) || eos.contains(&next_i) || out.len() >= cfg.max_new_tokens {
                        break 'decode;
                    }
                } else {
                    accept_ema = 0.85 * accept_ema;
                    mismatch = Some((i, next_i));
                    break;
                }
            }

            if let Some((i, next_i)) = mismatch {
                let keep_rows = i + 1;
                crate::norm::stage("spec:restore", || cache.restore_spec(&snaps, keep_rows))
                    .map_err(PipelineError::from)?;
                if let Some(spec) = spec.as_mut() {
                    let s_keep = stream
                        .narrow(0, 0, keep_rows)
                        .and_then(|t| t.contiguous())
                        .map_err(|e| PipelineError::Model(format!("spec stream: {e}")))?;
                    let mut t_keep = Vec::with_capacity(keep_rows);
                    t_keep.extend_from_slice(&drafts[..i]);
                    t_keep.push(next_i);
                    spec.push_real(s_keep, t_keep);
                }
                token = next_i;
                continue;
            }

            let bonus = crate::norm::stage("spec:head2", || -> Result<u32, PipelineError> {
                Ok(sampler.sample(&row(&logits_all, t_len - 1)?)?)
            })?;
            if let Some(spec) = spec.as_mut() {
                let mut t_keep = Vec::with_capacity(t_len);
                t_keep.extend_from_slice(&drafts);
                t_keep.push(bonus);
                spec.push_real(stream, t_keep);
            }
            token = bonus;
        }
        let decode_ms = decode_start.elapsed().as_millis();
        if let Some((h, p, r)) = self.model.zc_stats() {
            if crate::seg_graph::trace() {
                use std::sync::atomic::Ordering::Relaxed;
                eprintln!("[qwen4_exp] графы декода: захватов {}, запусков {}, обычных проходов отрезка {}", crate::seg_graph::CAPTURES.load(Relaxed), crate::seg_graph::LAUNCHES.load(Relaxed), crate::seg_graph::EAGER.load(Relaxed));
            }
            eprintln!("[qwen4_exp] zero-copy: попаданий в слоты {:.1} % ({h} из {p}), резидентов {r}", 100.0 * h as f64 / p.max(1) as f64);
        }
        if let (Some(cache), Some(st)) = (self.model.expert_cache(), self.model.expert_cache_stats())
        {
            let gb = |x: usize| x as f64 / (1u64 << 30) as f64;
            let (rsv, used) = match self.model.device {
                Device::Cuda(o) => {
                    synaptix_core::device::cuda::experts_pool_stats(o).unwrap_or((0, 0))
                }
                _ => (0, 0),
            };
            eprintln!(
                "[qwen4_exp] кэш экспертов: {} шт / {:.2} ГБ при потолке {:.2} ГБ (пул {:.2}/{:.2} ГБ),                  попаданий {}, промахов {}, подкачано {} за {} мс",
                st.resident,
                gb(st.bytes),
                gb(cache.capacity_bytes()),
                gb(used as usize),
                gb(rsv as usize),
                st.hits,
                st.misses,
                st.fetched,
                st.fetch_millis,
            );
        }
        self.spec_counters.add(drafted, accepted);
        if drafted > 0 {
            eprintln!(
                "[qwen4_exp] спекуляция: принято {accepted} из {drafted} ({:.0}%), токенов за прогон {:.2} (суффикс {suffix_hits})",
                100.0 * accepted as f32 / drafted as f32,
                out.len() as f32 / runs.max(1) as f32
            );
        }

        // Кэш больше не нужен как заимствование — записываем точку возврата
        // в сессию. Порядок важен: `boundary` снят до декода, а декод успел
        // дописать в кэш свои токены; сравнение префикса на следующем ходу
        // идёт по `ids`, откат — по снимку.
        let absorbed = cache.seq_len.saturating_sub(prompt_ids.len()).min(out.len());
        if let (Some(s), true) = (session.as_deref_mut(), keep) {
            // Точка возврата прежняя (`ids`, `snap`, `media`) — продолжение
            // с живого кэша знает весь этот ход.
            s.full_ids.clear();
            s.full_ids.extend_from_slice(prompt_ids);
            s.full_ids.extend_from_slice(&out[..absorbed]);
        } else if let (Some(s), Some(snap)) = (session, boundary) {
            let kept = &prompt_ids[..split.unwrap_or(prompt_ids.len())];
            s.ids = kept.to_vec();
            s.full_ids.clear();
            s.full_ids.reserve(prompt_ids.len() + absorbed);
            s.full_ids.extend_from_slice(prompt_ids);
            s.full_ids.extend_from_slice(&out[..absorbed]);
            s.snap = Some(snap);
            s.media = media_sigs(inputs, kept)?;
        }

        Ok((
            out.clone(),
            GenerationStats {
                prompt_tokens: prompt_ids.len(),
                new_tokens: out.len(),
                prefill_ms,
                decode_ms,
            },
            reuse,
        ))
    }

    /// Префилл отрезка `span` промпта поверх `cache` (его `seq_len` стоит на
    /// `span.start`). Возвращает логиты последней позиции отрезка; `stream`
    /// — куда положить её поток для MTP-головы (нужен только последнему
    /// отрезку хода).
    #[allow(clippy::too_many_arguments)]
    fn prefill_span(
        &self,
        prompt_ids: &[u32],
        media: &[(u32, Tensor)],
        cache: &mut ModelCache,
        span: std::ops::Range<usize>,
        by_layers: bool,
        chunk: &mut usize,
        cfg: &GenerationConfig,
        pos: RopePositions,
        sink: &mut dyn StreamSink,
        mut stream: Option<&mut Option<Tensor>>,
    ) -> Result<Tensor, PipelineError> {
        let tokens = &prompt_ids[span.clone()];
        // Отрезку достаются только те строки медиа, чьи заполнители в нём.
        let span_media = media_for_chunk(prompt_ids, media, span.start, tokens.len())?;
        // Короткий отрезок (хвост за точкой возврата) послойно не гоняем:
        // поднимать ради него всю стопку экспертов незачем.
        if by_layers && tokens.len() > cfg.prefill_batch {
            // Страховка послойного прохода: оценка чанка по свободной VRAM —
            // лишь оценка, а OOM посреди слоя иначе роняет весь ход (synthos
            // повторяет его с тем же чанком). Откатываем кэш к состоянию до
            // отрезка и идём чанком вдвое меньше.
            let pre_prefill = cache.snapshot().map_err(PipelineError::from)?;
            loop {
                let attempt = no_grad(|| -> Result<_, ModelError> {
                    let (hidden, last_stream) =
                        self.model.prefill_by_layers(tokens, &span_media, cache, *chunk, pos)?;
                    if let Some(out) = stream.as_deref_mut() {
                        *out = Some(last_stream);
                    }
                    self.model.lm_head_forward(&hidden)
                });
                match attempt {
                    Ok(l) => return Ok(l),
                    Err(e) if *chunk > MIN_LAYER_CHUNK && is_oom(&e) => {
                        cache.restore(&pre_prefill).map_err(PipelineError::from)?;
                        if let Some(out) = stream.as_deref_mut() {
                            *out = None;
                        }
                        let next = (*chunk / 2).max(MIN_LAYER_CHUNK);
                        eprintln!(
                            "[qwen4_exp] OOM в послойном префилле на чанке {} ({e}); \
                             откат кэша, повтор чанком {next}",
                            *chunk
                        );
                        if let Some(ec) = self.model.expert_cache() {
                            ec.clear_scratch();
                            if let Device::Cuda(ord) = self.model.device {
                                let _ = synaptix_core::device::cuda::synchronize_all(ord);
                                let _ = synaptix_core::device::cuda::trim_activations_pool(ord);
                            }
                            ec.fit_to_vram(activation_reserve_prefill(
                                &self.config,
                                tokens.len().min(next),
                                tokens.len(),
                            ));
                        }
                        *chunk = next;
                    }
                    Err(e) => return Err(e.into()),
                }
            }
        }
        Ok(no_grad(|| -> Result<_, ModelError> {
            let mut last = None;
            let mut offset = span.start;
            while offset < span.end {
                // Stop посреди длинного префилла: между чанками, а не только
                // после первого токена (на 100k+ токенов префилл идёт минутами).
                if sink.interrupted() {
                    return Err(ModelError::Forward(synaptix_llm_common::INTERRUPTED.into()));
                }
                if let Some(ec) = self.model.expert_cache() {
                    ec.refit_if_short();
                }
                let take = cfg.prefill_batch.min(span.end - offset);
                let part = &prompt_ids[offset..offset + take];
                let slice = media_for_chunk(prompt_ids, media, offset, take)?;
                let done = offset + take >= span.end;
                match stream.as_deref_mut().filter(|_| done) {
                    Some(out) => {
                        let (hidden, s) =
                            self.model.forward_media_with_stream(part, &slice, cache, pos)?;
                        *out = Some(last_row(&s)?);
                        last = Some(self.model.lm_head_forward(&last_row(&hidden)?)?);
                    }
                    None => {
                        last = Some(self.model.forward_media_last(part, &slice, cache, pos)?);
                    }
                }
                synaptix_llm_common::prefill_progress::add(take);
                offset += take;
            }
            last.ok_or_else(|| ModelError::Forward("пустой префилл".into()))
        })?)
    }
}

fn row(t: &Tensor, i: usize) -> Result<Tensor, ModelError> {
    t.narrow(0, i, 1)
        .and_then(|x| x.contiguous())
        .map_err(|e| ModelError::Forward(format!("строка {i}: {e}")))
}

fn last_row(t: &Tensor) -> Result<Tensor, ModelError> {
    row(t, t.dims()[0] - 1)
}

/// Считать ли длинный префилл слой за слоем. `SYN_QWEN4EXP_LAYER_MAJOR=0`
/// возвращает прежний порядок (чанк целиком через все слои).
fn layer_major() -> bool {
    std::env::var("SYN_QWEN4EXP_LAYER_MAJOR").map(|v| v.trim() != "0").unwrap_or(true)
}

/// `SYN_QWEN4EXP_SPEC=1|0` — принудительно; иначе `default`.
fn speculation_on(default: bool) -> bool {
    std::env::var("SYN_QWEN4EXP_SPEC").map(|v| v.trim() != "0").unwrap_or(default)
}

/// Строки медиа-эмбеддингов, попадающие в чанк префилла `[offset, offset+len)`.
/// Заполнители нумеруются по всему промпту, поэтому при нарезке нужно взять
/// ровно те строки, чьи слоты попали в чанк.
fn media_for_chunk(
    prompt: &[u32],
    media: &[(u32, Tensor)],
    offset: usize,
    len: usize,
) -> Result<Vec<(u32, Tensor)>, ModelError> {
    if media.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(media.len());
    for (pad, feats) in media {
        let before = prompt[..offset].iter().filter(|t| *t == pad).count();
        let inside = prompt[offset..offset + len].iter().filter(|t| *t == pad).count();
        if inside == 0 {
            continue;
        }
        let rows = feats
            .narrow(0, before, inside)
            .and_then(|t| t.contiguous())
            .map_err(|e| ModelError::Forward(format!("медиа: срез строк: {e}")))?;
        out.push((*pad, rows));
    }
    Ok(out)
}

/// Мультимодальные позиции RoPE. `SYN_QWEN4EXP_MROPE=0` возвращает
/// одномерные — для сверки с прежним поведением.
fn mrope_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("SYN_QWEN4EXP_MROPE").map(|v| v.trim() != "0").unwrap_or(true)
    })
}

fn prefill_chunk() -> usize {
    std::env::var("SYN_QWEN4EXP_PREFILL_CHUNK")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|v| *v > 0)
        .unwrap_or(DEFAULT_PREFILL_CHUNK)
}

/// Сколько VRAM уйдёт под KV и ключи индексатора при полном окне.
fn model_kv_reserve(cfg: &Qwen4ExpConfig, max_seq: usize, kv: DType) -> usize {
    let qsa = cfg
        .layer_types
        .iter()
        .filter(|t| matches!(t, crate::config::LayerType::Qsa))
        .count();
    // Квантованный KV — байт на элемент плюс масштаб на каждые 32.
    let kv_elem = if kv == DType::MXFP8 { 33 } else { 32 * 2 };
    let per_token = 2 * cfg.num_key_value_heads * cfg.head_dim * kv_elem / 32
        + if cfg.indexer.compress_ratio > 0 {
            cfg.indexer.head_dim * 2 / cfg.indexer.compress_ratio
        } else {
            0
        };
    qsa * max_seq * per_token
}

/// Сколько VRAM обязано остаться свободным под активации хода на `tokens`
/// токенов разом.
///
/// Префилл держит поток скрытых состояний на ВЕСЬ промпт сразу: `[T,
/// hc_count, hidden]` в f32 — у Qwen3.8-Flash-Next это 40 КБ на токен, и ещё
/// столько же уходит на копии между слоями. MoE поверх этого собирает и
/// разбирает `T × top_k` строк. Всё это считается ПОСЛЕ того, как эксперты
/// уже заняли своё, поэтому кэш обязан ужаться заранее, а не ловить OOM.
/// Сколько токенов разом считает декод (шаг + спекулятивный черновик).
const DECODE_TOKENS: usize = 8;

/// Нижняя граница чанка послойного префилла: мельче — групповому GEMM
/// экспертов достаётся по три десятка строк, и префилл встаёт на запусках.
const MIN_LAYER_CHUNK: usize = 4096;

/// Резерв под префилл: активации чанка плюс поток hyper-connections всех
/// `stream_tokens` токенов послойного прохода (одна копия F16, чанки
/// копируются в него и из него) и эмбеддинги промпта, живущие, пока поток
/// собирается. Раньше здесь закладывались две копии потока — и ровно
/// столько `prefill_by_layers` держал по факту, так что на 146k токенов
/// кэшу экспертов оставалось меньше группы.
fn activation_reserve_prefill(cfg: &Qwen4ExpConfig, chunk_tokens: usize, stream_tokens: usize) -> usize {
    let per_token = cfg.hc_count.max(1) * cfg.hidden_size * 2 + cfg.hidden_size * 2;
    let stream = stream_tokens.saturating_mul(per_token);
    activation_reserve(cfg, chunk_tokens).saturating_add(stream)
}

/// Чанк послойного префилла под свободную VRAM. На 24 ГБ при промпте у cap
/// модели (262k) поток hyper-connections и KV забирают ≈9 ГБ, и на
/// активации чанка 16k (≈7 ГБ с запасом) места уже нет: кэш экспертов
/// ужимался до минимума, а пул активаций всё равно упирался в OOM на слое
/// 4 (журнал 11.09.2026). Чанк делим пополам, пока активации чанка вместе
/// с потоком не влезают в свободное за вычетом слоя экспертов (меньше слоя
/// в кэше — и каждый чанк перечитывает стопку). Замер 250k: чанк 8192
/// проходит с 0,1 ГБ запаса, 16384 падает; по этой формуле выходит 4096.
/// Нижняя граница 4096: мельче — групповому GEMM экспертов достаётся по
/// три десятка строк, и префилл встаёт на запусках ядер.
fn layer_major_chunk(cfg: &Qwen4ExpConfig, device: Device, want: usize, stream_tokens: usize) -> usize {
    // `SYN_QWEN4EXP_LAYER_CHUNK` — чанк в обход оценки (для A/B и проверки
    // отката по OOM).
    if let Some(forced) = std::env::var("SYN_QWEN4EXP_LAYER_CHUNK")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|v| *v > 0)
    {
        return forced;
    }
    if want <= MIN_LAYER_CHUNK {
        return want;
    }
    let Device::Cuda(ord) = device else { return want };
    let Ok((free, _)) = synaptix_core::device::cuda::mem_info(ord) else {
        return want;
    };
    // Кэш экспертов может ужаться до своего минимума — его slab'ы тоже наши.
    let cache_min: usize = 1 << 30;
    let room =
        free + synaptix_core::memory::expert_arena::reserved_bytes().saturating_sub(cache_min);
    // Слой экспертов NVFP4: три проекции по полбайта на вес плюс масштабы.
    let layer_experts =
        cfg.moe.num_experts * (cfg.hidden_size * cfg.moe.moe_intermediate_size * 3 / 2) * 17 / 16;
    // Поток на все токены (эмбеддинги живут только до цикла по слоям, к
    // чанкам они уже отпущены).
    let stream = stream_tokens.saturating_mul(cfg.hc_count.max(1) * cfg.hidden_size * 2);
    // Накладные, которых нет в учёте: арена держит slab'ы под огрызки и под
    // группу GEMM, вынутую из кэша по `Arc` (2,5 ГБ slab'ов при кэше в 1 ГБ
    // на 250k), пул активаций не переиспользует часть слабины.
    let overhead: usize = 3 << 30;
    let budget = room.saturating_sub(layer_experts + stream + overhead);
    let mut chunk = want;
    while chunk > MIN_LAYER_CHUNK && activation_reserve(cfg, chunk) > budget {
        chunk /= 2;
    }
    let chunk = chunk.max(MIN_LAYER_CHUNK);
    if chunk < want {
        eprintln!(
            "[qwen4_exp] чанк послойного префилла {want} → {chunk}: на активации чанка \
             остаётся {:.1} ГБ (свободно {:.1} ГБ, поток {} ток {:.1} ГБ)",
            budget as f64 / (1u64 << 30) as f64,
            room as f64 / (1u64 << 30) as f64,
            stream_tokens,
            stream as f64 / (1u64 << 30) as f64,
        );
    }
    chunk
}

/// Ошибка аллокатора CUDA о нехватке памяти (в любой из его формулировок).
fn is_oom<E: std::fmt::Display>(e: &E) -> bool {
    let s = e.to_string();
    s.contains("OUT_OF_MEMORY") || s.contains("out of memory") || s.contains(": OOM")
}

/// Декод MoE без синхронизации — по умолчанию (`SYN_QWEN4EXP_ZC=0` — прежний
/// путь). Включается сам лишь у одноблобных экспертов с зеркалом в RAM;
/// NVFP4-бандл идёт прежним путём.
fn zc_on() -> bool {
    std::env::var("SYN_QWEN4EXP_ZC").map(|v| v.trim() != "0").unwrap_or(true)
}

/// Zero-copy для экспертов с раздельными масштабами (NVFP4/MXFP8): включено
/// по умолчанию (на Blackwell использует перемешанное зеркало + FP4 Tensor
/// Core `gemv_indexed` + CUDA-графы).
fn zc_split_on() -> bool {
    std::env::var("SYN_QWEN4EXP_ZC_SPLIT").map(|v| v.trim() != "0").unwrap_or(true)
}

/// Потолок старого кэша экспертов при zero-copy: он нужен только префиллу
/// (стрим слоя группами). `SYN_QWEN4EXP_ZC_PREFILL_GB`.
fn zc_prefill_cache_bytes() -> usize {
    let gb = std::env::var("SYN_QWEN4EXP_ZC_PREFILL_GB").ok().and_then(|v| v.trim().parse::<f64>().ok()).unwrap_or(2.5);
    (gb * (1u64 << 30) as f64) as usize
}

impl Qwen4ExpPipeline {
    /// Перед префиллом длиннее `SYN_QWEN4EXP_ZC_RELEASE` (1024) токенов —
    /// отдать слоты zero-copy под активации; частоты остаются затравкой.
    fn zc_release_for_prefill(&self, new_tokens: usize) {
        let Some(pool) = &self.zc_pool else { return };
        let limit = std::env::var("SYN_QWEN4EXP_ZC_RELEASE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1024usize);
        if pool.slots_per_layer() == 0 {
            return;
        }
        // Короткий префилл слоты не трогает, пока под его активации есть место. Слоты занимают всю свободную
        // VRAM, кроме запаса на декод; если запас между ходами съела соседняя модель службы (TTS, ASR),
        // слоты отдаются и на коротком префилле — иначе ход падает по OOM.
        let tight = new_tokens > DECODE_TOKENS
            && match self.model.device {
                Device::Cuda(ord) => {
                    let free = synaptix_core::device::cuda::mem_info(ord).map(|m| m.0).unwrap_or(usize::MAX);
                    let held = self.model.expert_cache().map(|c| c.used_bytes()).unwrap_or(0);
                    let tight = free.saturating_add(held) < (1usize << 30);
                    if tight {
                        eprintln!(
                            "[qwen4_exp] zero-copy: свободно {:.1} ГБ — слоты отданы под префилл {new_tokens} токенов",
                            (free + held) as f64 / (1u64 << 30) as f64
                        );
                    }
                    tight
                }
                _ => false,
            };
        if new_tokens <= limit && !tight {
            return;
        }
        self.model.zc_release();
        if let Some(h) = &self.mtp {
            h.zc_release();
        }
        pool.set_slots_per_layer(0);
        if let Device::Cuda(ord) = self.model.device {
            let _ = synaptix_core::device::cuda::synchronize_all(ord);
            let _ = synaptix_core::device::cuda::trim_activations_pool(ord);
        }
    }

    /// Уплотнить VRAM сессии перед раздачей слотов: KV рос на префилле
    /// кусками и остался размазанным по страницам пула активаций вперемешку с
    /// уже освобождёнными временными буферами — драйвер такие страницы не
    /// забирает (на 200K это 1,5 ГБ, 15 слотов на слой). Кэш уезжает на хост,
    /// пул отдаётся целиком, кэш возвращается подряд. Порог слабины —
    /// `SYN_QWEN4EXP_COMPACT_MB` (512; 0 — не уплотнять).
    fn compact_session_vram(&self, cache: &mut ModelCache) {
        let Some(pool) = &self.zc_pool else { return };
        if pool.slots_per_layer() != 0 {
            return;
        }
        let Device::Cuda(ord) = self.model.device else { return };
        let limit = std::env::var("SYN_QWEN4EXP_COMPACT_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(512);
        if limit == 0 {
            return;
        }
        let _ = synaptix_core::device::cuda::synchronize_all(ord);
        let _ = synaptix_core::device::cuda::trim_activations_pool(ord);
        let Ok((rsv, used)) = synaptix_core::device::cuda::activations_pool_stats(ord) else { return };
        if rsv.saturating_sub(used) < limit << 20 {
            return;
        }
        let t = Instant::now();
        let moved = match cache.park_to_host() {
            Ok(m) => m,
            Err(e) => {
                eprintln!("[qwen4_exp] уплотнение VRAM: кэш не уехал на хост: {e}");
                return;
            }
        };
        let _ = synaptix_core::device::cuda::synchronize_all(ord);
        let _ = synaptix_core::memory::cuda_pool::hard_trim_all_pools_device(ord);
        if let Err(e) = cache.unpark_to(self.model.device) {
            eprintln!("[qwen4_exp] уплотнение VRAM: кэш не вернулся на карту: {e}");
            return;
        }
        let (rsv2, used2) = synaptix_core::device::cuda::activations_pool_stats(ord).unwrap_or((0, 0));
        let gb = |x: u64| x as f64 / (1u64 << 30) as f64;
        eprintln!(
            "[qwen4_exp] уплотнение VRAM: пул активаций {:.2}/{:.2} → {:.2}/{:.2} ГБ, перенесено {:.2} ГБ за {:.2} с",
            gb(used), gb(rsv), gb(used2), gb(rsv2), gb(moved as u64), t.elapsed().as_secs_f64()
        );
    }

    /// Назначить размер пула слотов один раз, на первом декоде: свободная
    /// VRAM за вычетом запаса под активации следующего префилла, поровну на
    /// MoE-слои (48 + голова MTP).
    fn size_zc_pool(&self) {
        let Some(pool) = &self.zc_pool else { return };
        if pool.slots_per_layer() != 0 {
            return;
        }
        let Device::Cuda(ord) = self.model.device else { return };
        if let Some(cache) = self.model.expert_cache() {
            // На декоде с zero-copy старый кэш экспертов не нужен — сжимаем до
            // 256 МБ, освобождая VRAM под слоты zero-copy (на префилле потолок
            // 2,5 ГБ возвращается через `fit_to_vram`).
            cache.set_capacity((256usize << 20).min(cache.ceiling_bytes()));
        }
        // Все пулы, включая общий: после длинного префилла он держит
        // гигабайты освобождённых временных буферов.
        let _ = synaptix_core::memory::cuda_pool::hard_trim_all_pools_device(ord);
        let Ok((free, total)) = synaptix_core::device::cuda::mem_info(ord) else { return };
        if std::env::var("SYN_QWEN4EXP_TRACE_MEM").is_ok() {
            let gb = |x: u64| x as f64 / (1u64 << 30) as f64;
            let (ar, au) = synaptix_core::device::cuda::activations_pool_stats(ord).unwrap_or((0, 0));
            let (wr, wu) = synaptix_core::device::cuda::weights_pool_stats(ord).unwrap_or((0, 0));
            let (er, eu) = synaptix_core::device::cuda::experts_pool_stats(ord).unwrap_or((0, 0));
            eprintln!(
                "[qwen4_exp] VRAM перед слотами: свободно {:.2} из {:.2} ГБ; пул активаций {:.2}/{:.2}, весов {:.2}/{:.2}, экспертов {:.2}/{:.2} ГБ; KV по расчёту {:.2} ГБ",
                gb(free as u64), gb(total as u64), gb(au), gb(ar), gb(wu), gb(wr), gb(eu), gb(er),
                {
                    let (dr, du) = synaptix_core::memory::cuda_pool::cuda_mempool_stats(ord).unwrap_or((0, 0));
                    eprintln!("[qwen4_exp] общий пул {:.2}/{:.2} ГБ", gb(du), gb(dr));
                    0.0
                },
            );
        }
        // Запас — только на декод: перед длинным префиллом слоты отдаются
        // (`zc_release_for_prefill`) и собираются заново после него.
        // Плюс место соседям по карте: слоты забирали всю свободную VRAM, и любая малая модель службы,
        // пришедшая между ходами или во время хода (озвучка, распознавание речи — 0,3–1,7 ГБ), либо
        // вытесняла эту модель целиком (перезагрузка на каждом сообщении), либо роняла ход по OOM.
        // `SYN_QWEN4EXP_ZC_HEADROOM_MB` (2048; 0 — всё под слоты).
        let headroom = std::env::var("SYN_QWEN4EXP_ZC_HEADROOM_MB").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(2048) << 20;
        let reserve = decode_reserve(&self.config) + (768usize << 20) + headroom;
        let layers = self.config.num_hidden_layers + self.mtp.is_some() as usize;
        // Реальный размер эксперта из стопок бандла (IQ3_S-128 = 7/16, NVFP4 = 9/16 и т.д.).
        let m = &self.config.moe;
        let per_expert = self.zc_expert_bytes.max(1);
        let slots = (free.saturating_sub(reserve) / layers.max(1) / per_expert).min(m.num_experts);
        let min_req = pool.min_slots().min(m.num_experts);
        if slots < min_req {
            // Не оставляем мёртвое ненулевое значение в пуле — иначе следующий
            // ход не пересчитает слоты даже после освобождения VRAM.
            pool.set_slots_per_layer(0);
            if let Some(cache) = self.model.expert_cache() {
                cache.fit_to_vram(decode_reserve(&self.config));
            }
            eprintln!(
                "[qwen4_exp] zero-copy: мало свободной VRAM ({:.1} ГБ, слотов {} < порога {}) — откат на кэш экспертов",
                free as f64 / (1u64 << 30) as f64,
                slots,
                min_req,
            );
            return;
        }
        pool.set_slots_per_layer(slots);
        eprintln!(
            "[qwen4_exp] zero-copy: слотов VRAM {} на слой ({:.1} ГБ), свободно было {:.1} ГБ",
            slots,
            (slots * layers * per_expert) as f64 / (1u64 << 30) as f64,
            free as f64 / (1u64 << 30) as f64
        );
    }
}

/// Запас VRAM на декоде: активации горстки токенов — мегабайты, и прежний
/// пол в 2 ГБ (он для префилла) отнимал у кэша экспертов ~450 экспертов —
/// на 200K контекста это заметная доля попаданий. На нехватку кэш всё равно
/// отдаёт память через `Reclaimable`. `SYN_QWEN4EXP_DECODE_RESERVE_MB`.
fn decode_reserve(cfg: &Qwen4ExpConfig) -> usize {
    let floor_mb = std::env::var("SYN_QWEN4EXP_DECODE_RESERVE_MB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(768);
    let hidden = cfg.hidden_size;
    let per_token = cfg.hc_count.max(1) * hidden * 4 * 3 + cfg.moe.num_experts_per_tok * hidden * 2 * 5;
    (floor_mb << 20) + DECODE_TOKENS * per_token
}

fn activation_reserve(cfg: &Qwen4ExpConfig, tokens: usize) -> usize {
    let hidden = cfg.hidden_size;
    // поток hyper-connections (f32) с копиями + перестановки MoE: сбор строк,
    // выходы экспертов, их сборка, взвешивание и обратная перестановка —
    // пять живых копий `T × top_k × hidden` разом.
    let per_token = cfg.hc_count.max(1) * hidden * 4 * 3
        + cfg.moe.num_experts_per_tok * hidden * 2 * 5;
    const FLOOR: usize = 2 << 30;
    FLOOR + tokens.saturating_mul(per_token)
}

/// Подогнать ёмкость кэша экспертов под то, что реально осталось на карте
/// после подъёма весов.
///
/// Ужимается именно ЁМКОСТЬ, а не потолок: расклад «свободно минус KV на всё
/// окно минус активации самого длинного чанка префилла» — это худший случай
/// префилла, а на декоде свободно втрое больше, и кэш там и есть источник
/// скорости. Пока это опускало потолок навсегда, кэш оставался ужатым на всю
/// жизнь модели: в чате он замирал на 7 ГБ при девяти свободных, эксперты
/// перечитывались с хоста каждый шаг, и декод шёл вдвое медленнее замеров
/// CLI на том же бандле. Потолок остаётся тем, что заказан настройкой, а
/// пофазный `fit_to_vram` в `generate_media_streaming` двигает ёмкость в обе
/// стороны; на OOM аллокатор всё равно заберёт своё через `Reclaimable`.
fn fit_cache_to_vram(cache: &Arc<ExpertCache>, cfg: &Qwen4ExpConfig, device: Device, kv_reserve: usize) {
    let Device::Cuda(ordinal) = device else { return };
    let Ok((free, _total)) = synaptix_core::device::cuda::mem_info(ordinal) else {
        return;
    };
    let reserve = kv_reserve + activation_reserve(cfg, prefill_chunk());
    let capacity = cache.fit_to_vram(reserve);
    if capacity >= cache.ceiling_bytes() {
        return;
    }
    let gb = |x: usize| x as f64 / (1u64 << 30) as f64;
    eprintln!(
        "[qwen4_exp] кэш экспертов на старте {:.1} ГБ из потолка {:.1} ГБ: свободно {:.1} ГБ, \
         под KV всего окна и активации префилла нужно {:.1} ГБ (на декоде ёмкость вернётся)",
        gb(capacity),
        gb(cache.ceiling_bytes()),
        gb(free),
        gb(reserve),
    );
}

/// `SYN_QWEN4EXP_EXPERT_CACHE_GB` (0 — грузить эксперты целиком на
/// устройство, как раньше); по умолчанию 12 ГБ, и только для моделей, чьи
/// эксперты заведомо не влезают в память карты.
fn expert_cache_for(cfg: &Qwen4ExpConfig, device: Device) -> Option<Arc<ExpertCache>> {
    if !matches!(device, Device::Cuda(_)) {
        return None;
    }
    let requested = std::env::var("SYN_QWEN4EXP_EXPERT_CACHE_GB")
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok());
    let big = cfg.moe.num_experts * cfg.num_hidden_layers >= 1024;
    // Потолок — верхняя граница, а не бронь: каждая фаза хода зовёт
    // `fit_to_vram` и опускает ёмкость под реально свободную VRAM, а на OOM
    // аллокатор забирает своё через `Reclaimable`. Замеры на 125B (RTX 5090
    // Laptop 24 ГБ) дают плато скорости декода как раз на 16–18 ГБ кэша, и
    // прежние 12 ГБ отсекали его без всякой пользы.
    let gb = match requested {
        Some(v) if v <= 0.0 => return None,
        Some(v) => v,
        None if big => 16.0,
        None => return None,
    };
    Some(ExpertCache::new(device, (gb * (1u64 << 30) as f64) as usize))
}

#[derive(Debug, thiserror::Error)]
pub enum PipelineError {
    #[error("load: {0}")]
    Load(String),
    #[error("model: {0}")]
    Model(String),
    #[error("tokenize: {0}")]
    Tokenize(String),
}

impl From<ModelError> for PipelineError {
    fn from(e: ModelError) -> Self {
        PipelineError::Model(e.to_string())
    }
}
