use std::path::Path;

use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::precision::PrecisionConfig;
use synaptix_core::tensor::Tensor;
use synaptix_tokenizer::hf::HfTokenizer;
use synaptix_tokenizer::Tokenizer;

use crate::config::HybridConfig;
use crate::mrope;
use synaptix_llm_common::model::RopePositions;
use crate::loader::HybridWeights;
use crate::model::{DecoderModel, ModelError};

pub use synaptix_llm_common::generate::{GenerationConfig, GenerationStats, StreamSink};

/// M-RoPE на медиа-промпте включён по умолчанию; `SYN_HYBRID_MROPE=0` —
/// выключатель для A/B-сравнения с 1D-позициями.
/// Строки медиа-эмбеддингов, чьи заполнители попадают в `[offset, offset+len)`
/// промпта. Заполнители нумеруются по всему промпту, поэтому при префилле
/// хвоста из каждой модальности берутся ровно строки его слотов.
fn media_rows_for(
    prompt: &[u32],
    inputs: &[MediaInput],
    offset: usize,
    len: usize,
) -> Result<Vec<(u32, synaptix_core::tensor::Tensor)>, PipelineError> {
    let mut out = Vec::with_capacity(inputs.len());
    for m in inputs {
        let before = prompt[..offset].iter().filter(|t| **t == m.pad).count();
        let inside = prompt[offset..offset + len].iter().filter(|t| **t == m.pad).count();
        if inside == 0 {
            continue;
        }
        let avail = m.embeds.dims()[0];
        if before + inside > avail {
            return Err(PipelineError::Forward(format!(
                "заполнитель {}: в промпте {} строк эмбеддингов, а vision дал {avail}",
                m.pad,
                before + inside
            )));
        }
        let rows = m
            .embeds
            .narrow(0, before, inside)
            .and_then(|t| t.contiguous())
            .map_err(|e| PipelineError::Forward(format!("медиа: срез строк: {e}")))?;
        out.push((m.pad, rows));
    }
    Ok(out)
}

fn mrope_enabled() -> bool {
    std::env::var("SYN_HYBRID_MROPE").map(|v| v != "0").unwrap_or(true)
}

/// Дефолтный chunk префилла гибрида. Крупный кусок окупается на длинном
/// контексте: блоки, отданные хосту, едут по PCIe один раз на кусок, а ядра
/// внимания и GDN работают на полной сетке (Qwen3.8-27B, 128К: 256 → 237 с,
/// 2048 → 87 с, 4096 → 79 с; 8192 — 77 с, но 30К уже медленнее). Активации
/// куска (~0.6 МБ на токен у 27B) планирует `fit_vram` фасада через
/// [`HybridPipeline::prefill_act_bytes`]; блоки, уступившие им место, декод
/// того же хода получает обратно (префилл — отдельным проходом).
pub const DEFAULT_PREFILL_CHUNK: usize = 4096;

/// Границы чанков ОБЯЗАНЫ быть кратны CS=64 GDN-скана: не-кратный разрез
/// mid-stream оставляет состояние частичного внутреннего чанка, расходящееся
/// с single-shot (проверено prefill_chunk_divergence: 64/128/256 bit-exact,
/// 47/73/100 — max_abs_diff ~2.5-3.0). 0 → дефолт; иное — округление к 64.
/// Внутренний чанк GDN-скана (`CS` в `model.rs`): границы префилла и точки
/// возврата префикс-KV обязаны быть кратны ему.
pub const GDN_CHUNK: usize = 64;

pub fn effective_prefill_chunk(requested: usize) -> usize {
    let c = if requested == 0 { DEFAULT_PREFILL_CHUNK } else { requested };
    (c.max(64) / 64) * 64
}

/// Сколько VRAM оставлять под башню зрения с её активациями при кэше
/// экспертов в карте (~1.1 ГБ весов F16 у SigLIP-башни MiniCPM-V / Qwen-VL).
pub const VISION_RESERVE_BYTES: usize = 3 << 29;
/// Потолок токенов видео WeMM-Video: 64 группы × 384 (128 кадров при
/// total_pixels 25 165 824) — короткий клип упирается в 768 на группу.
const WEMM_VIDEO_TOKENS: usize = 24_576;
/// Системная реплика шаблона Audio Flamingo Next (подставляется им самим,
/// если своей нет).
pub const AF_NEXT_SYSTEM: &str = "You are Audio Flamingo-Next, a multimodal assistant for language and audio. On each turn you receive an optional audio clip which may contain speech, music, or ambient sounds and optional text, you will receive at least one or both; use your world knowledge and reasoning to help the user with any task. Interpret the entirety of the content of any input audio—regardless of whether the user calls it audio, speech, music, or sound.";

pub struct HybridPipeline {
    pub model: DecoderModel,
    pub mtp: Option<synaptix_llm_common::mtp::MtpModule>,
    pub vision: Option<synaptix_vlm_qwen3::VisionTower>,
    /// Башня MiniCPM-V 4.7 (SigLIP с оконным объединителем) — у бандлов
    /// `minicpmv4_7`; картинка раскладывается на холсте M-RoPE по
    /// `config.canvas`.
    pub vision_minicpm: Option<synaptix_vlm_minicpm::MiniCpmVision>,
    pub tokenizer: HfTokenizer,
    pub config: HybridConfig,
    pub add_bos: bool,
    /// Черновиков на шаг сверки MTP у этой модели (настройка пользователя);
    /// 0 — умолчание процесса ([`mtp_depth`]).
    pub mtp_depth: std::sync::atomic::AtomicUsize,
}

/// Разметка видео в промпте: сколько групп кадров, сколько токенов на
/// группу и таймкод каждой.
#[derive(Debug, Clone)]
/// Закодированный звук: строки для заполнителей, deepstack (MOSS-Audio) и
/// блок промпта.
pub struct AudioEncoding {
    pub embeds: synaptix_core::tensor::Tensor,
    pub deepstack: Vec<synaptix_core::tensor::Tensor>,
    pub prompt_block: String,
}

pub struct VideoPromptInfo {
    pub groups: usize,
    pub tokens_per_group: usize,
    pub timestamps: Vec<f64>,
    /// Merged-сетка `(h, w)` одной группы кадров — для M-RoPE.
    pub grid_hw: (usize, usize),
    /// WeMM-Video со звуком: `<|audio_pad|>` каждой группы (после её
    /// видеотокенов, до `<|vision_end|>`); пусто — видео без звука.
    pub audio_groups: Vec<usize>,
}

/// Вложения одной модальности для [`HybridPipeline::generate_with_media`]:
/// id токена-заполнителя, эмбеддинги всех блоков подряд (в порядке
/// появления в промпте) и merged-сетка каждого блока. Пустой `grids` —
/// сетки неизвестны, промпт идёт по 1D-позициям без M-RoPE.
pub struct MediaInput {
    pub pad: u32,
    pub embeds: synaptix_core::tensor::Tensor,
    pub grids: Vec<(usize, usize)>,
    /// MiniCPM-V 4.7: раскладка каждой картинки (миниатюра и срезы) для
    /// холстового M-RoPE; пусто у остальных архитектур.
    pub layouts: Vec<synaptix_vlm_minicpm::ImageLayout>,
    /// Deepstack (MOSS-Audio): по тензору `[строки embeds, hidden]` на каждый
    /// из первых блоков LLM — прибавляется к выходу блока на позициях
    /// заполнителя `pad`; пусто — без deepstack.
    pub deepstack: Vec<synaptix_core::tensor::Tensor>,
}

impl MediaInput {
    pub fn new(pad: u32, embeds: synaptix_core::tensor::Tensor, grids: Vec<(usize, usize)>) -> Self {
        Self { pad, embeds, grids, layouts: Vec::new(), deepstack: Vec::new() }
    }
}

impl VideoPromptInfo {
    /// Всего токенов видео (кадры и звук).
    pub fn tokens(&self) -> usize {
        self.groups * self.tokens_per_group + self.audio_groups.iter().sum::<usize>()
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
            if let Some(n) = self.audio_groups.get(g) {
                s.push_str(&"<|audio_pad|>".repeat(*n));
            }
            s.push_str("<|vision_end|>");
        }
        s
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct MtpStats {
    pub steps: usize,
    pub drafted: usize,
    pub accepted: usize,
}

impl MtpStats {
    pub fn acceptance(&self) -> f32 {
        if self.drafted == 0 {
            0.0
        } else {
            self.accepted as f32 / self.drafted as f32
        }
    }
}

/// Трасса VRAM по чанкам префилла (`SYN_TRACE_PREFILL_MEM=1`). Показывает, что
/// именно растёт на длинном промпте: живые аллокации (утечка/кэш) или
/// зарезервированное пулом (churn скретчей). Без переменной — ноль накладных.
fn trace_prefill_mem(device: Device, off: usize, total: usize) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("SYN_TRACE_PREFILL_MEM").is_ok()) {
        return;
    }
    let Device::Cuda(ord) = device else { return };
    let mb = |b: u64| b / (1024 * 1024);
    let (free, _) = synaptix_core::device::cuda::mem_info(ord).unwrap_or((0, 0));
    let (rsv, used) = synaptix_core::memory::cuda_pool::cuda_mempool_stats(ord).unwrap_or((0, 0));
    let (arsv, aused) = synaptix_core::device::cuda::activations_pool_stats(ord).unwrap_or((0, 0));
    let (wrsv, wused) = synaptix_core::device::cuda::weights_pool_stats(ord).unwrap_or((0, 0));
    eprintln!(
        "[PREFILL_MEM] {off}/{total} ток: free={} MB, default rsv={}/{} MB, активации rsv={}/{} MB, staging rsv={}/{} MB, наш учёт={:.0} MB",
        (free / (1024 * 1024)) as u64,
        mb(rsv),
        mb(used),
        mb(arsv),
        mb(aused),
        mb(wrsv),
        mb(wused),
        synaptix_core::memory::cuda_pool::cuda_allocated_mb()
    );
    if std::env::var("SYN_TRACE_PREFILL_MEM").as_deref() == Ok("trim") {
        let _ = synaptix_core::memory::cuda_pool::hard_trim_all_pools_device(ord);
        let (free2, _) = synaptix_core::device::cuda::mem_info(ord).unwrap_or((0, 0));
        let (rsv2, used2) = synaptix_core::memory::cuda_pool::cuda_mempool_stats(ord).unwrap_or((0, 0));
        eprintln!(
            "[PREFILL_MEM]   после sync+trim: free={} MB, пул rsv={} MB used={} MB",
            (free2 / (1024 * 1024)) as u64,
            mb(rsv2),
            mb(used2)
        );
    }
}

impl HybridPipeline {
    /// Пик активаций префилла `tokens` новых токенов сверх весов и KV:
    /// (байт, кусок). Кусок ограничивает пик — дальше он не растёт.
    /// Оценка по замеру Qwen3.8-27B: ~0.6 МБ на токен куска при
    /// hidden + intermediate = 22.5К (прогоны 30К с куском 256 и 2048).
    pub fn prefill_act_bytes(&self, tokens: usize, requested_chunk: usize) -> (usize, usize) {
        let chunk = effective_prefill_chunk(requested_chunk);
        let per_token = (self.model.config.hidden_size + self.model.config.intermediate_size) * 28;
        (tokens.min(chunk) * per_token, chunk)
    }

    pub fn load(path: impl AsRef<Path>, device: Device, dtype: DType) -> Result<Self, PipelineError> {
        // Веса — в default-пул, отдельно от пула активаций (иначе free-list
        // одного пула деградирует за длинный префилл, см.
        // `synaptix_core::device::cuda::activations_pool`).
        let _weights = synaptix_core::device::cuda::WeightsAllocGuard::for_device(device);
        let weights =
            HybridWeights::load(path, device, dtype).map_err(|e| PipelineError::Load(e.to_string()))?;
        let config = weights.config.clone();
        let tokenizer = HfTokenizer::from_bytes(&weights.tokenizer_json)
            .map_err(|e| PipelineError::Load(format!("tokenizer: {e}")))?;
        let cap = config.max_position_embeddings;
        let dcfg = config.to_decoder_config();
        let model = DecoderModel::build_auto(&dcfg, &weights, device, dtype, dtype, dtype, dtype, dtype, cap)
            .map_err(|e| PipelineError::Model(e.to_string()))?;
        Ok(Self { model, mtp: None, vision: None, vision_minicpm: None, tokenizer, config, add_bos: false, mtp_depth: Default::default() })
    }

    pub fn load_with_precision(
        path: impl AsRef<Path>,
        device: Device,
        precision: PrecisionConfig,
        max_seq: Option<usize>,
    ) -> Result<Self, PipelineError> {
        // Веса — в default-пул, отдельно от пула активаций (иначе free-list
        // одного пула деградирует за длинный префилл, см.
        // `synaptix_core::device::cuda::activations_pool`).
        let _weights = synaptix_core::device::cuda::WeightsAllocGuard::for_device(device);
        let weights = HybridWeights::load(path, device, precision.compute)
            .map_err(|e| PipelineError::Load(e.to_string()))?;
        let config = weights.config.clone();
        let tokenizer = HfTokenizer::from_bytes(&weights.tokenizer_json)
            .map_err(|e| PipelineError::Load(format!("tokenizer: {e}")))?;
        let cap = max_seq.unwrap_or(config.max_position_embeddings);
        let dcfg = config.to_decoder_config();
        let model = DecoderModel::build_auto(
            &dcfg, &weights, device, precision.compute, precision.attn_w, precision.mlp_w, precision.lm_head, precision.embed, cap,
        )
        .map_err(|e| PipelineError::Model(e.to_string()))?
        // БАГ-ФИКС: пробросить kv-dtype (--kv-dtype mxfp8) в модель. Без этого
        // model.kv_dtype оставался compute(F16) → MXFP8-KV игнорировался, KV
        // аллоцировался F16 и decode шёл по f16-flash (qwen3-pipeline это делал).
        .with_kv_cache_dtype(precision.kv);
        Ok(Self { model, mtp: None, vision: None, vision_minicpm: None, tokenizer, config, add_bos: false, mtp_depth: Default::default() })
    }

    /// Как [`Self::load_with_precision`], но у MoE-модели эксперты сразу
    /// уходят в RAM, а на карте остаются блоки и кэш экспертов (без попытки
    /// резидентной загрузки). Нужна обучению: модель, едва влезающая на карту
    /// целиком, не оставила бы места активациям.
    pub fn load_with_experts_in_ram(
        path: impl AsRef<Path>,
        device: Device,
        precision: PrecisionConfig,
        max_seq: Option<usize>,
    ) -> Result<Self, PipelineError> {
        let _weights = synaptix_core::device::cuda::WeightsAllocGuard::for_device(device);
        let weights = HybridWeights::load(path, device, precision.compute)
            .map_err(|e| PipelineError::Load(e.to_string()))?;
        let config = weights.config.clone();
        let tokenizer = HfTokenizer::from_bytes(&weights.tokenizer_json)
            .map_err(|e| PipelineError::Load(format!("tokenizer: {e}")))?;
        let cap = max_seq.unwrap_or(config.max_position_embeddings);
        let dcfg = config.to_decoder_config();
        let block_device = (dcfg.has_moe_ffn() && device.is_cuda()).then_some(Device::Cpu);
        let model = DecoderModel::build_ext(
            &dcfg, &weights, device, block_device, precision.compute, precision.attn_w, precision.mlp_w, precision.lm_head,
            precision.embed, cap,
        )
        .map_err(|e| PipelineError::Model(e.to_string()))?
        .with_kv_cache_dtype(precision.kv);
        Ok(Self { model, mtp: None, vision: None, vision_minicpm: None, tokenizer, config, add_bos: false, mtp_depth: Default::default() })
    }

    pub fn load_with_precision_mtp(
        path: impl AsRef<Path>,
        device: Device,
        precision: PrecisionConfig,
        max_seq: Option<usize>,
        enable_mtp: bool,
    ) -> Result<Self, PipelineError> {
        // Веса — в default-пул, отдельно от пула активаций (иначе free-list
        // одного пула деградирует за длинный префилл, см.
        // `synaptix_core::device::cuda::activations_pool`).
        let _weights = synaptix_core::device::cuda::WeightsAllocGuard::for_device(device);
        let path = path.as_ref();
        let mut me = Self::load_with_precision(path, device, precision, max_seq)?;
        if !enable_mtp || me.config.mtp_num_hidden_layers == 0 {
            return Ok(me);
        }
        if precision.compute != DType::F16 {
            eprintln!(
                "[hybrid] MTP пропущен: спекулятивный путь требует compute=F16, получено {:?}",
                precision.compute
            );
            return Ok(me);
        }
        // Проверка черновика (2 токена) без CUDA-графа дороже, чем выигрыш
        // от принятых черновиков: у Ornith-1.5-35B-A3B (MoE) шаг проверки
        // 11,7 мс против 6,2 мс у графового шага одного токена — 76–82 %
        // принятия дают 104–125 ток/с против 136–161 без MTP. Пока граф
        // префилла не берёт MoE, голову не грузим (и место на карте не
        // занимаем). `SYN_MTP_EAGER=1` — грузить всё равно.
        if !me.mtp_graph_supported() && std::env::var("SYN_MTP_EAGER").as_deref() != Ok("1") {
            eprintln!("[hybrid] MTP пропущен: проверка черновиков у этой модели идёт без CUDA-графа и медленнее обычного декода (SYN_MTP_EAGER=1 — включить)");
            return Ok(me);
        }
        let weights = HybridWeights::load(path, device, precision.compute)
            .map_err(|e| PipelineError::Load(e.to_string()))?;
        if !synaptix_llm_common::mtp::present(&weights) {
            return Ok(me);
        }
        let cap = max_seq.unwrap_or(me.config.max_position_embeddings);
        let dcfg = me.config.to_decoder_config();
        let module = synaptix_llm_common::mtp::MtpModule::build(
            &dcfg,
            me.config.mtp_num_hidden_layers,
            &weights,
            device,
            precision.compute,
            precision.attn_w,
            precision.mlp_w,
            precision.lm_head,
            precision.embed,
            cap,
        )
        .map_err(|e| PipelineError::Model(format!("mtp: {e}")))?;
        // Кэш головы — в том же формате, что основной KV: плотный F16 на
        // 262К контекста занимал 1.07 ГБ видеопамяти (MXFP8 — вдвое меньше).
        // На ответ это не влияет: черновик головы проверяет основная модель.
        // `SYN_MTP_KV_DENSE=1` — прежний плотный кэш.
        let mut module = module;
        if std::env::var_os("SYN_MTP_KV_DENSE").is_none() {
            module.layers = module.layers.with_kv_cache_dtype(precision.kv);
        }
        me.mtp = Some(module);
        Ok(me)
    }

    /// Эксперты MoE — с карты в RAM (лениво из бандла через закреплённое
    /// зеркало): модели целиком на карте не хватило памяти на ход.
    pub fn offload_experts(&mut self, path: impl AsRef<Path>) -> Result<bool, PipelineError> {
        let weights = HybridWeights::load(path, self.model.device, self.model.dtype)
            .map_err(|e| PipelineError::Load(e.to_string()))?;
        self.model.offload_experts(&weights).map_err(|e| PipelineError::Model(e.to_string()))
    }

    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    pub fn graph_decode_supported(&self) -> bool {
        matches!(self.model.device, Device::Cuda(_))
            && self.model.dtype == DType::F16
            // MXFP8-KV/голова/эмбеддинги графу не мешают: append, flash-декод
            // и gather берут позицию и токен из device-буферов шага.
            // При частичном оффлоаде блоки приезжают с хоста каждый ход, и
            // адреса их весов меняются — захваченный граф ссылался бы на
            // освобождённую память.
            && self.model.blocks_all_resident()
            && !self.model.embed_on_host()
            // Эксперты в RAM с кэшем: слитый шаг с чтением top-k на хосте —
            // device-шаг без захвата графа (см. `generate_with_graph_resume`).
            && self.model.device_step_ready()
    }

    /// Захватывать ли MTP-шаг в CUDA-граф. Та же арифметика, что у
    /// [`Self::graph_decode_supported`], без требования F16-compute.
    /// Квантованный KV (политика по умолчанию с 07.09.2026) и MXFP8-голова
    /// графу не мешают: `forward_prefill_dev` пишет и читает MXFP8-кэш по
    /// device-позиции (+11 % к декоду qwen3.8-27b: 41 против 37 ток/с).
    fn mtp_graph_supported(&self) -> bool {
        // MoE-гибрид (Qwen3.5/3.6-MoE) `make_prefill_state` не берёт.
        self.model.blocks_all_resident() && !self.model.embed_on_host() && self.model.config.graph_prefill_ok()
    }


    fn build_mtp_graph(
        &self,
        kv: &mut synaptix_llm_common::KvCache,
        t_step: usize,
    ) -> Result<MtpGraph, PipelineError> {
        use synaptix_core::grad::no_grad;
        use synaptix_infer::graph_capture::GraphCapturer;
        use synaptix_infer::InferError;

        let ord = match self.model.device {
            Device::Cuda(o) => o,
            _ => return Err(PipelineError::Forward("MTP-граф требует CUDA".into())),
        };
        let mut state = self
            .model
            .make_prefill_state(t_step)
            .map_err(|e| PipelineError::Forward(format!("prefill state: {e}")))?;
        self.model
            .sync_decode_host_state(kv)
            .map_err(|e| PipelineError::Forward(format!("mtp graph sync host: {e}")))?;
        self.model
            .sync_decode_dev_state(kv)
            .map_err(|e| PipelineError::Forward(format!("mtp graph sync dev: {e}")))?;
        let seq0 = kv.seq_len;
        let snap = kv
            .snapshot_linear()
            .map_err(|e| PipelineError::Forward(format!("mtp graph snapshot: {e}")))?;

        state
            .update(&vec![0u32; t_step], seq0 as u32)
            .map_err(|e| PipelineError::Forward(format!("mtp graph warmup update: {e}")))?;
        let stream = synaptix_core::device::cuda::default_stream(ord)
            .map_err(|e| PipelineError::Forward(format!("stream: {e}")))?;
        let mut capturer = GraphCapturer::new(3);
        let graph = {
            let model = &self.model;
            let state_ref = &mut state;
            let kv_ref = &mut *kv;
            no_grad(|| {
                capturer.capture_with(&stream, |_s| {
                    model
                        .forward_prefill_dev(state_ref, kv_ref)
                        .map_err(|e| InferError::Other(e.to_string()))
                })
            })
        }
        .map_err(|e| PipelineError::Forward(format!("mtp graph capture: {e}")))?;
        let _ = graph.upload();

        kv.restore_linear(&snap)
            .map_err(|e| PipelineError::Forward(format!("mtp graph restore: {e}")))?;
        kv.seq_len = seq0;
        Ok(MtpGraph {
            state,
            graph,
            stream,
            hidden_size: self.config.hidden_size,
        })
    }


    pub fn load_vision(
        &mut self,
        path: impl AsRef<Path>,
        dtype: DType,
    ) -> Result<bool, PipelineError> {
        let path = path.as_ref();
        // Эксперты в RAM с кэшем на карте: после хода кэш занял всё свободное
        // (`fit_expert_cache` оставляет лишь свой резерв), башне нужно
        // `VISION_RESERVE_BYTES` — вытесняем ровно недостающее по факту
        // свободной VRAM (ёмкость при этом могла быть и выше занятого).
        if let Some(cache) = self.model.expert_cache() {
            if let Device::Cuda(o) = self.model.device {
                if let Ok((free, _)) = synaptix_core::device::cuda::mem_info(o) {
                    if free < VISION_RESERVE_BYTES {
                        let want = cache
                            .used_bytes()
                            .saturating_sub(VISION_RESERVE_BYTES - free)
                            .max(synaptix_llm_common::moe::MIN_CACHE_BYTES);
                        cache.set_capacity(want);
                        cache.trim_to(want);
                    }
                }
            }
        }
        if synaptix_vlm_minicpm::bundle_has_vision(path) {
            let tower = synaptix_vlm_minicpm::load_from_bundle(path, self.model.device, dtype)
                .map_err(|e| PipelineError::Load(format!("vision (minicpm): {e}")))?;
            self.vision_minicpm = Some(tower);
            return Ok(true);
        }
        if !synaptix_vlm_qwen3::bundle_has_vision(path) {
            return Ok(false);
        }
        let tower = synaptix_vlm_qwen3::load_from_bundle(path, self.model.device, dtype)
            .map_err(|e| PipelineError::Load(format!("vision: {e}")))?;
        self.vision = Some(tower);
        Ok(true)
    }

    pub fn has_vision(&self) -> bool {
        self.vision.is_some() || self.vision_minicpm.is_some()
    }

    /// Башня MiniCPM-V (холстовая раскладка картинок), а не Qwen-VL.
    pub fn is_minicpm(&self) -> bool {
        self.config.canvas.is_some()
    }

    /// Есть ли в бандле компонент vision-башни — без её загрузки.
    pub fn bundle_has_vision(path: impl AsRef<Path>) -> bool {
        let path = path.as_ref();
        synaptix_vlm_qwen3::bundle_has_vision(path) || synaptix_vlm_minicpm::bundle_has_vision(path)
    }

    /// Выгружает башню и возвращает её память пулу устройства.
    pub fn release_vision(&mut self) {
        let had = self.vision.take().is_some() | self.vision_minicpm.take().is_some();
        if had {
            if let Device::Cuda(o) = self.model.device {
                let _ = synaptix_core::memory::cuda_pool::hard_trim_all_pools_device(o);
            }
        }
    }

    /// MiniCPM-V 4.7: картинка → миниатюра и срезы → эмбеддинги всех
    /// кропов подряд `[Σtokens, hidden]` и раскладка (для заполнителя и
    /// холстового M-RoPE). `max_tokens` ограничивает число срезов: при
    /// нехватке бюджета картинка идёт одной миниатюрой.
    pub fn encode_image_minicpm(
        &self,
        path: impl AsRef<Path>,
        max_tokens: Option<usize>,
    ) -> Result<(synaptix_core::tensor::Tensor, synaptix_vlm_minicpm::ImageLayout), PipelineError> {
        use synaptix_core::grad::no_grad;
        let tower = self
            .vision_minicpm
            .as_ref()
            .ok_or_else(|| PipelineError::Model("vision-башня MiniCPM не загружена".into()))?;
        let mut limits = synaptix_vlm_minicpm::PreprocessLimits::default();
        let mf = tower.config.merge_factor();
        let mut prepared = synaptix_vlm_minicpm::prepare_image(path.as_ref(), &tower.config, limits, self.model.device)
            .map_err(|e| PipelineError::Load(format!("image: {e}")))?;
        if let Some(n) = max_tokens.filter(|n| *n > 0) {
            if prepared.layout.tokens(mf) > n && limits.slice_mode {
                limits.slice_mode = false;
                prepared = synaptix_vlm_minicpm::prepare_image(path.as_ref(), &tower.config, limits, self.model.device)
                    .map_err(|e| PipelineError::Load(format!("image: {e}")))?;
            }
        }
        let feats = no_grad(|| tower.forward_image(&prepared))
            .map_err(|e| PipelineError::Forward(format!("vision forward: {e}")))?;
        Ok((feats, prepared.layout))
    }

    /// Строка-заполнитель картинки MiniCPM-V в тексте промпта (миниатюра и
    /// срезы в `<image>`/`<slice>`). Номер картинки проставляется позже
    /// ([`synaptix_vlm_minicpm::layout::IMAGE_ID_MARK`] → порядковый номер в
    /// промпте), здесь — метка.
    pub fn minicpm_prompt_block(&self, layout: &synaptix_vlm_minicpm::ImageLayout) -> Result<String, PipelineError> {
        let tower = self
            .vision_minicpm
            .as_ref()
            .ok_or_else(|| PipelineError::Model("vision-башня MiniCPM не загружена".into()))?;
        Ok(synaptix_vlm_minicpm::placeholder(
            layout,
            tower.config.merge_factor(),
            None,
            &synaptix_vlm_minicpm::PlaceholderTokens::default(),
        ))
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

    /// Как [`Self::encode_image`], но с потолком на число vision-токенов
    /// (см. [`Self::image_limits`]).
    pub fn encode_image_limited(
        &self,
        path: impl AsRef<Path>,
        max_tokens: Option<usize>,
    ) -> Result<synaptix_core::tensor::Tensor, PipelineError> {
        let limits = self.image_limits(max_tokens)?;
        self.encode_image(path, limits)
    }

    pub fn encode_image(
        &self,
        path: impl AsRef<Path>,
        limits: synaptix_vlm_qwen3::PreprocessLimits,
    ) -> Result<synaptix_core::tensor::Tensor, PipelineError> {
        self.encode_image_with_grid(path, limits).map(|(t, _)| t)
    }

    /// Как [`Self::encode_image`], плюс merged-сетка `(h, w)` картинки —
    /// нужна M-RoPE, чтобы разложить токены блока по строкам и столбцам.
    pub fn encode_image_with_grid(
        &self,
        path: impl AsRef<Path>,
        limits: synaptix_vlm_qwen3::PreprocessLimits,
    ) -> Result<(synaptix_core::tensor::Tensor, (usize, usize)), PipelineError> {
        use synaptix_core::grad::no_grad;
        let tower = self
            .vision
            .as_ref()
            .ok_or_else(|| PipelineError::Model("vision-башня не загружена".into()))?;
        let prepared = synaptix_vlm_qwen3::prepare_image(
            path,
            &tower.config,
            limits,
            self.model.device,
        )
        .map_err(|e| PipelineError::Load(format!("image: {e}")))?;
        let m = tower.config.spatial_merge_size.max(1);
        let grid_hw = (prepared.grid.h / m, prepared.grid.w / m);
        let feats = no_grad(|| tower.forward(&prepared.patches, prepared.grid))
            .map_err(|e| PipelineError::Forward(format!("vision forward: {e}")))?;
        Ok((feats, grid_hw))
    }

    /// Как [`Self::encode_image_with_grid`], плюс deepstack-отводы башни
    /// (`[токены, hidden]` на слот) — у Qwen3-VL они прибавляются к первым
    /// блокам LLM на местах заполнителей; у башни без deepstack — пусто.
    pub fn encode_image_deepstack(
        &self,
        path: impl AsRef<Path>,
        max_tokens: Option<usize>,
    ) -> Result<(synaptix_core::tensor::Tensor, (usize, usize), Vec<synaptix_core::tensor::Tensor>), PipelineError> {
        use synaptix_core::grad::no_grad;
        let limits = self.image_limits(max_tokens)?;
        let tower = self
            .vision
            .as_ref()
            .ok_or_else(|| PipelineError::Model("vision-башня не загружена".into()))?;
        if tower.deepstack_len() == 0 {
            let (f, g) = self.encode_image_with_grid(path, limits)?;
            return Ok((f, g, Vec::new()));
        }
        let prepared = synaptix_vlm_qwen3::prepare_image(path, &tower.config, limits, self.model.device)
            .map_err(|e| PipelineError::Load(format!("image: {e}")))?;
        let m = tower.config.spatial_merge_size.max(1);
        let grid_hw = (prepared.grid.h / m, prepared.grid.w / m);
        let (feats, ds) = no_grad(|| tower.forward_deepstack(&prepared.patches, prepared.grid))
            .map_err(|e| PipelineError::Forward(format!("vision forward: {e}")))?;
        Ok((feats, grid_hw, ds))
    }

    /// Как [`Self::encode_image_limited`], плюс merged-сетка картинки.
    pub fn encode_image_limited_with_grid(
        &self,
        path: impl AsRef<Path>,
        max_tokens: Option<usize>,
    ) -> Result<(synaptix_core::tensor::Tensor, (usize, usize)), PipelineError> {
        let limits = self.image_limits(max_tokens)?;
        self.encode_image_with_grid(path, limits)
    }

    pub fn image_token_count(
        &self,
        path: impl AsRef<Path>,
        limits: synaptix_vlm_qwen3::PreprocessLimits,
    ) -> Result<usize, PipelineError> {
        let tower = self
            .vision
            .as_ref()
            .ok_or_else(|| PipelineError::Model("vision-башня не загружена".into()))?;
        let img = synaptix_io::image::png::load_image(path, Device::Cpu)
            .map_err(|e| PipelineError::Load(format!("image: {e}")))?;
        let dims = img.dims();
        let (nh, nw) = synaptix_vlm_qwen3::preprocess::smart_resize(
            dims[1],
            dims[2],
            tower.config.size_factor(),
            limits,
        );
        let p = tower.config.patch_size;
        Ok((nh / p) * (nw / p) / tower.config.merge_unit())
    }

    /// Кодирует видео: сэмплинг кадров (ffprobe/ffmpeg) → башня по группам
    /// кадров. Блок промпта собирает [`VideoPromptInfo::prompt_block`] —
    /// с таймкодом каждой группы, как у HF-процессора Qwen3-VL.
    pub fn encode_video(
        &self,
        path: impl AsRef<Path>,
    ) -> Result<(synaptix_core::tensor::Tensor, VideoPromptInfo), PipelineError> {
        self.encode_video_limited(path, None)
    }

    /// Потолок vision-токенов видео по умолчанию (на все группы кадров).
    pub fn video_token_budget(&self) -> usize {
        if self.config.wemm {
            WEMM_VIDEO_TOKENS
        } else {
            synaptix_vlm_qwen3::VideoLimits::default().max_total_tokens
        }
    }

    /// Системная реплика по умолчанию: WeMM-Video обучен с
    /// «You are a helpful assistant.» (`processor_config.json`).
    pub fn default_system_prompt(&self) -> Option<&'static str> {
        if self.config.af_next {
            return Some(AF_NEXT_SYSTEM);
        }
        (self.config.wemm || self.config.moss_audio).then_some("You are a helpful assistant.")
    }

    /// Что ставится после каждого медиаблока перед текстом: у WeMM-Video —
    /// `\n` (`WeMMProcessor._messages`), у HF-шаблона Qwen-VL — ничего.
    pub fn media_separator(&self) -> &'static str {
        if self.config.wemm || self.config.moss_audio { "\n" } else { "" }
    }

    /// Есть ли у модели аудио-башня (WeMM-Video) — по `audio_config`.
    pub fn bundle_audio_config(path: impl AsRef<Path>) -> Option<crate::wemm_audio::AudioConfig> {
        let bundle = synaptix_bundle::Bundle::open(path.as_ref()).ok()?;
        let bytes = bundle.read_file("config.json").ok()?;
        crate::wemm_audio::AudioConfig::from_config_json(&bytes)
    }

    /// Звук → эмбеддинги аудио-башни (WeMM-Video или MOSS-Audio), deepstack
    /// и блок промпта. Башня читается из `bundle` на время вызова.
    pub fn encode_audio(
        &self,
        bundle: impl AsRef<Path>,
        audio: impl AsRef<Path>,
    ) -> Result<AudioEncoding, PipelineError> {
        let bundle = bundle.as_ref();
        if self.config.audio_token_id.is_none() {
            return Err(PipelineError::Model("config.json без audio_token_id".into()));
        }
        if self.config.omni {
            let bytes = synaptix_bundle::Bundle::open(bundle)
                .ok()
                .and_then(|b| b.read_file("config.json").ok().map(|c| c.into_owned()))
                .ok_or_else(|| PipelineError::Model("config.json не читается".into()))?;
            let cfg = crate::omni_audio::OmniAudioConfig::from_config_json(&bytes)
                .ok_or_else(|| PipelineError::Model("audio_config Qwen3-Omni не разобран".into()))?;
            let e = crate::omni_audio::encode(bundle, &cfg, audio.as_ref(), self.model.device)?;
            return Ok(AudioEncoding { embeds: e.embeds, deepstack: Vec::new(), prompt_block: e.prompt_block });
        }
        if self.config.af_next {
            let bytes = synaptix_bundle::Bundle::open(bundle)
                .ok()
                .and_then(|b| b.read_file("config.json").ok().map(|c| c.into_owned()))
                .ok_or_else(|| PipelineError::Model("config.json не читается".into()))?;
            let cfg = crate::af_audio::AfConfig::from_config_json(&bytes)
                .ok_or_else(|| PipelineError::Model("audio_config AF-Next не разобран".into()))?;
            let e = crate::af_audio::encode(bundle, &cfg, audio.as_ref(), self.model.device)?;
            return Ok(AudioEncoding { embeds: e.embeds, deepstack: Vec::new(), prompt_block: e.prompt_block });
        }
        if self.config.moss_audio {
            let bytes = synaptix_bundle::Bundle::open(bundle)
                .ok()
                .and_then(|b| b.read_file("config.json").ok().map(|c| c.into_owned()))
                .ok_or_else(|| PipelineError::Model("config.json не читается".into()))?;
            let cfg = crate::moss_audio::MossAudioConfig::from_config_json(&bytes)
                .ok_or_else(|| PipelineError::Model("audio_config MOSS не разобран".into()))?;
            let e = crate::moss_audio::encode(bundle, &cfg, audio.as_ref(), self.model.device)?;
            return Ok(AudioEncoding { embeds: e.embeds, deepstack: e.deepstack, prompt_block: e.prompt_block });
        }
        let cfg = Self::bundle_audio_config(bundle)
            .ok_or_else(|| PipelineError::Model("в бандле нет аудио-башни (audio_config)".into()))?;
        let (embeds, info) = crate::wemm_audio::encode_audio(bundle, &cfg, audio.as_ref(), self.model.device)?;
        Ok(AudioEncoding { embeds, deepstack: Vec::new(), prompt_block: info.prompt_block() })
    }

    /// Есть ли у модели аудио-башня (WeMM-Video, MOSS-Audio).
    pub fn has_audio_tower(&self, bundle: impl AsRef<Path>) -> bool {
        self.config.audio_token_id.is_some()
            && (self.config.moss_audio || self.config.af_next || self.config.omni || Self::bundle_audio_config(bundle).is_some())
    }

    /// [`Self::encode_video`] с потолком vision-токенов на всё видео
    /// (`None` — умолчание) — фасад урезает бюджет, когда башне не хватает
    /// VRAM рядом с весами LLM.
    pub fn encode_video_limited(
        &self,
        path: impl AsRef<Path>,
        max_total_tokens: Option<usize>,
    ) -> Result<(synaptix_core::tensor::Tensor, VideoPromptInfo), PipelineError> {
        self.encode_video_with_audio(path, max_total_tokens, None).map(|(v, info, _)| (v, info))
    }

    /// Видео вместе со звуковой дорожкой (WeMM-Video, `use_audio_in_video`):
    /// `bundle` — откуда грузить аудио-башню; `None` или модель без неё —
    /// только кадры. Третий элемент — эмбеддинги звука `[Σ audio_groups,
    /// hidden]` в порядке групп (дорожки нет — `None`).
    pub fn encode_video_with_audio(
        &self,
        path: impl AsRef<Path>,
        max_total_tokens: Option<usize>,
        bundle: Option<&Path>,
    ) -> Result<(synaptix_core::tensor::Tensor, VideoPromptInfo, Option<synaptix_core::tensor::Tensor>), PipelineError> {
        self.encode_video_with_config(path, None, None, max_total_tokens, bundle)
    }

    pub fn encode_video_with_config(
        &self,
        path: impl AsRef<Path>,
        target_fps: Option<f32>,
        max_frames: Option<usize>,
        max_total_tokens: Option<usize>,
        bundle: Option<&Path>,
    ) -> Result<(synaptix_core::tensor::Tensor, VideoPromptInfo, Option<synaptix_core::tensor::Tensor>), PipelineError> {
        use synaptix_core::grad::no_grad;
        let path = path.as_ref();
        let audio_cfg = bundle.filter(|_| self.config.audio_token_id.is_some()).and_then(|b| Self::bundle_audio_config(b).map(|c| (b, c)));
        let audio = match &audio_cfg {
            Some((b, cfg)) => crate::wemm_audio::encode_video_track(b, cfg, path, self.model.device)?.map(|(e, d)| (e, d, cfg.second_per_window)),
            None => None,
        };
        let mut limits = synaptix_vlm_qwen3::VideoLimits::default();
        if self.config.wemm {
            limits.max_frames = 128;
            limits.max_total_tokens = WEMM_VIDEO_TOKENS;
            limits.pixel_policy = Some(synaptix_vlm_qwen3::VideoPixelPolicy::WEMM);
        }
        if let Some(fps) = target_fps.filter(|v| *v > 0.0) {
            limits.target_fps = fps;
        }
        if let Some(mf) = max_frames.filter(|v| *v > 0) {
            limits.max_frames = mf;
        }
        if let Some(cap) = max_total_tokens.filter(|v| *v > 0) {
            limits.max_total_tokens = cap.max(limits.min_group_tokens);
        }
        let tower = self
            .vision
            .as_ref()
            .ok_or_else(|| PipelineError::Model("vision-башня не загружена".into()))?;
        let synaptix_vlm_qwen3::PreparedVideo { patches, grid, group_timestamps, frame_indices, fps } =
            synaptix_vlm_qwen3::prepare_video(
                path,
                &tower.config,
                limits,
                self.model.device,
            )
            .map_err(|e| PipelineError::Load(format!("video: {e}")))?;
        let feats = no_grad(|| tower.forward(&patches, grid))
            .map_err(|e| PipelineError::Forward(format!("vision forward: {e}")))?;
        // Сверка с эталоном: `SYN_DUMP_VIDEO=путь` → патчи и выход башни (f32).
        if let Some(dump) = std::env::var_os("SYN_DUMP_VIDEO") {
            let dump = std::path::PathBuf::from(dump);
            for (t, ext) in [(&patches, "patches.f32"), (&feats, "emb.f32")] {
                if let Ok(v) = t
                    .to_dtype(synaptix_core::dtype::DType::F32)
                    .and_then(|t| t.flatten_all())
                    .and_then(|t| t.to_vec1::<f32>())
                {
                    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                    let _ = std::fs::write(dump.with_extension(ext), bytes);
                }
            }
        }
        let m = tower.config.spatial_merge_size.max(1);
        let tps = tower.config.temporal_patch_size.max(1);
        let (audio_groups, audio_embeds, timestamps) = match audio {
            Some((embeds, duration, window)) => {
                let count = embeds.dims()[0];
                let groups = crate::wemm_audio::video_audio_groups(grid.t, frame_indices.len(), tps, count, duration, window);
                // Со звуком оригинал считает метку как (l + r) / (2·fps).
                let last = frame_indices.len().saturating_sub(1);
                let ts = (0..grid.t)
                    .map(|g| {
                        let l = frame_indices[(g * tps).min(last)] as f64;
                        let r = frame_indices[((g + 1) * tps - 1).min(last)] as f64;
                        (l + r) / (2.0 * fps)
                    })
                    .collect();
                (groups, Some(embeds), ts)
            }
            None => (Vec::new(), None, group_timestamps.iter().map(|&t| t as f64).collect()),
        };
        let info = VideoPromptInfo {
            groups: grid.t,
            tokens_per_group: (grid.h * grid.w) / tower.config.merge_unit(),
            timestamps,
            grid_hw: (grid.h / m, grid.w / m),
            audio_groups,
        };
        Ok((feats, info, audio_embeds))
    }

    /// Эмбеддинги промпта, где прогоны токенов-заполнителей заменены
    /// строками vision-эмбеддингов. `media` — `(pad_id, тензор)` по
    /// модальностям; тензор модальности — конкатенация всех её вложений в
    /// порядке появления в промпте, каждый прогон заполнителя забирает
    /// следующие `run` строк своим курсором (у видео таких прогонов —
    /// по одному на группу кадров).
    fn embed_with_media(
        &self,
        ids: &[u32],
        media: &[(u32, &synaptix_core::tensor::Tensor)],
    ) -> Result<synaptix_core::tensor::Tensor, PipelineError> {
        use synaptix_core::tensor::Tensor;
        let device = self.model.device;
        let hidden = self.config.hidden_size;
        let mut cursors = vec![0usize; media.len()];
        let is_pad = |id: u32| media.iter().position(|(pad, _)| *pad == id);
        let mut segments: Vec<Tensor> = Vec::new();
        let mut i = 0usize;
        while i < ids.len() {
            if let Some(mi) = is_pad(ids[i]) {
                let pad = ids[i];
                let start = i;
                while i < ids.len() && ids[i] == pad {
                    i += 1;
                }
                let run = i - start;
                let (_, emb) = media[mi];
                let avail = emb.dims()[0];
                let off = cursors[mi];
                if off + run > avail {
                    return Err(PipelineError::Forward(format!(
                        "блок заполнителя {pad}: нужно строк {}..{}, а vision дал {avail}",
                        off,
                        off + run
                    )));
                }
                cursors[mi] += run;
                let e = emb
                    .narrow(0, off, run)
                    .and_then(|t| t.contiguous())
                    .and_then(|t| t.to_dtype(self.model.dtype))
                    .and_then(|t| t.reshape(vec![1usize, run, hidden]))
                    .map_err(|e| PipelineError::Forward(e.to_string()))?;
                segments.push(e);
            } else {
                let start = i;
                while i < ids.len() && is_pad(ids[i]).is_none() {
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
        for (mi, (pad, emb)) in media.iter().enumerate() {
            if cursors[mi] != emb.dims()[0] {
                return Err(PipelineError::Forward(format!(
                    "заполнитель {pad}: в промпте {} строк эмбеддингов, а vision дал {}",
                    cursors[mi],
                    emb.dims()[0]
                )));
            }
        }
        let refs: Vec<&Tensor> = segments.iter().collect();
        Tensor::cat(&refs, 1).map_err(|e| PipelineError::Forward(e.to_string()))
    }

    /// Генерация по промпту с картинками: `image_embeds` — по тензору на
    /// картинку в порядке появления в промпте. Сетки неизвестны, поэтому
    /// без M-RoPE (см. [`Self::generate_with_media`]).
    pub fn generate_with_images(
        &self,
        prompt_ids: &[u32],
        image_embeds: &[synaptix_core::tensor::Tensor],
        gen_cfg: GenerationConfig,
        sink: &mut dyn StreamSink,
    ) -> Result<(Vec<u32>, GenerationStats), PipelineError> {
        use synaptix_core::tensor::Tensor;
        let refs: Vec<&Tensor> = image_embeds.iter().collect();
        let feats = Tensor::cat(&refs, 0).map_err(|e| PipelineError::Forward(e.to_string()))?;
        let pad = self
            .config
            .image_token_id
            .ok_or_else(|| PipelineError::Model("config.json без image_token_id".into()))?;
        let input = MediaInput::new(pad, feats, Vec::new());
        self.generate_with_media(prompt_ids, std::slice::from_ref(&input), gen_cfg, sink)
    }

    /// Генерация по промпту с картинками и/или видео. Эмбеддинги каждой
    /// модальности — конкатенация по порядку появления в промпте (см.
    /// [`Self::embed_with_media`]). Если конфиг несёт `mrope_section`, а у
    /// всех вложений известны сетки, позиции RoPE — мультимодальные
    /// (`crate::mrope`): префилл по таблицам на весь промпт, декод — по
    /// 1D со сдвигом. Спекулятивные пути (MTP / CUDA-graph) здесь не
    /// применяются — префилл идёт по готовым эмбеддингам.
    pub fn generate_with_media(
        &self,
        prompt_ids: &[u32],
        inputs: &[MediaInput],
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
        self.generate_with_media_resume(&mut kv, prompt_ids, inputs, gen_cfg, sink, None, None)
    }

    /// Как [`Self::generate_with_media`], но по ГОТОВОМУ кэшу: префилл
    /// стартует с `kv.seq_len` (префикс-KV), строки вложений берутся только
    /// для заполнителей хвоста. Вызывающий отвечает за то, что
    /// `prompt_ids[..kv.seq_len]` — ровно те токены (и те же эмбеддинги на
    /// местах заполнителей), что лежат в кэше, а linear-состояние GDN
    /// восстановлено на эту границу (см. `KvCache::snapshot_linear_full`).
    ///
    /// `on_prefill` зовётся на границе, кратной чанку GDN-скана, — там
    /// вызывающий снимает новую точку возврата, как в
    /// [`Self::generate_mtp_resume`]. Кэш MTP-головы этот путь не ведёт:
    /// декод после M-RoPE-промпта идёт по 1D-позициям со сдвигом, и
    /// спекуляция на нём не применяется.
    ///
    /// Пустой `inputs` — текстовый ход по сессии без MTP-головы (MiniCPM-V
    /// 4.7, гибрид без головы или с выключенным MTP): позиции обычные, путь
    /// тот же — префилл чанками, точка возврата по чанку GDN, device-декод.
    /// `resume_at` — как у [`Self::generate_mtp_resume`].
    pub fn generate_with_media_resume(
        &self,
        kv: &mut synaptix_llm_common::KvCache,
        prompt_ids: &[u32],
        inputs: &[MediaInput],
        gen_cfg: GenerationConfig,
        sink: &mut dyn StreamSink,
        resume_at: Option<usize>,
        mut on_prefill: Option<
            &mut dyn FnMut(usize, &synaptix_llm_common::KvCache) -> Result<(), PipelineError>,
        >,
    ) -> Result<(Vec<u32>, GenerationStats), PipelineError> {
        use synaptix_core::grad::no_grad;
        use synaptix_core::tensor::Tensor;

        if prompt_ids.is_empty() {
            return Err(PipelineError::Tokenize("empty prompt".into()));
        }
        // Промпт в том виде, в каком его видит текстовый путь: сессия
        // сравнивает префиксы именно по нему.
        let prompt = self.maybe_prepend_bos(prompt_ids);
        let prompt_ids = prompt.as_slice();

        // M-RoPE: таблицы cos/sin на весь промпт + сдвиг позиций декода.
        // Таблицы индексируются абсолютной позицией, поэтому префилл хвоста
        // с `kv.seq_len` берёт из них ровно свои строки.
        // MiniCPM-V 4.7: холст — позиции по раскладкам картинок и
        // спецтокенам `<image>`/`<slice>`; остальные — сетки блоков Qwen-VL.
        let canvas = self.config.canvas.filter(|_| {
            mrope_enabled() && !inputs.is_empty() && inputs.iter().all(|m| !m.layouts.is_empty())
        });
        // Аудиотокены WeMM-Video — обычные текстовые позиции (у оригинала
        // `get_rope_index` их не трогает), в M-RoPE участвуют только блоки
        // зрения. Без медиа зрения — обычные позиции текстового пути.
        let audio_pad = self.config.audio_token_id;
        let visual: Vec<&MediaInput> = inputs.iter().filter(|m| Some(m.pad) != audio_pad).collect();
        let mrope_on = mrope_enabled()
            && !visual.is_empty()
            && (canvas.is_some() || visual.iter().all(|m| !m.grids.is_empty()));
        let mrope_tables = match (&self.config.mrope, mrope_on) {
            (Some(spec), true) => {
                let positions = match canvas {
                    Some(c) => {
                        let image_pad = self
                            .config
                            .image_token_id
                            .ok_or_else(|| PipelineError::Model("config.json без image_token_id".into()))?;
                        let layouts: Vec<synaptix_vlm_minicpm::ImageLayout> = inputs
                            .iter()
                            .filter(|m| m.pad == image_pad)
                            .flat_map(|m| m.layouts.iter().cloned())
                            .collect();
                        let mf = self
                            .vision_minicpm
                            .as_ref()
                            .map(|t| t.config.merge_factor())
                            .unwrap_or(4);
                        let ids = synaptix_vlm_minicpm::CanvasIds {
                            image_token: image_pad,
                            image_start: c.image_start,
                            image_end: c.image_end,
                            slice_start: c.slice_start,
                            slice_end: c.slice_end,
                            newline: c.newline,
                        };
                        let cp = synaptix_vlm_minicpm::canvas_positions(prompt_ids, &layouts, mf, &ids)
                            .map_err(PipelineError::Forward)?;
                        mrope::Positions { pos: cp.pos, max_pos: cp.max_pos }
                    }
                    None => {
                        let grids: Vec<Vec<mrope::Grid3>> = visual
                            .iter()
                            .map(|m| m.grids.iter().map(|(h, w)| mrope::Grid3::image(*h, *w)).collect())
                            .collect();
                        let runs: Vec<mrope::MediaRuns> = visual
                            .iter()
                            .zip(&grids)
                            .map(|(m, g)| mrope::MediaRuns { pad: m.pad, grids: g })
                            .collect();
                        mrope::positions_3d(prompt_ids, &runs).map_err(PipelineError::Forward)?
                    }
                };
                let inv = self.config.rope_inv_freqs();
                let (mut cos, mut sin) = mrope::rope_tables(&positions.pos, &inv, &spec.section, spec.interleaved);
                // YaRN `attention_factor` — как у обычных таблиц RoPE.
                let ms = self.config.rope_mscale();
                if ms != 1.0 {
                    cos.iter_mut().chain(sin.iter_mut()).for_each(|x| *x *= ms);
                }
                let half = inv.len();
                let l = prompt_ids.len();
                let cos = Tensor::from_vec(cos, vec![l, half], self.model.device)
                    .map_err(|e| PipelineError::Forward(e.to_string()))?;
                let sin = Tensor::from_vec(sin, vec![l, half], self.model.device)
                    .map_err(|e| PipelineError::Forward(e.to_string()))?;
                Some((cos, sin, positions.decode_delta()))
            }
            _ => None,
        };
        let prefill_pos = match &mrope_tables {
            Some((cos, sin, _)) => RopePositions::Tables { cos, sin },
            None => RopePositions::Sequential,
        };
        let decode_pos = match &mrope_tables {
            Some((_, _, delta)) => RopePositions::Shifted(*delta),
            None => RopePositions::Sequential,
        };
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
        // Префикс-KV: всё до `kv.seq_len` уже посчитано на прошлом ходу.
        // Минус один токен — логиты нужно получить хотя бы из одного forward'а.
        let prefix = kv.seq_len.min(l.saturating_sub(1));
        kv.seq_len = prefix;
        // Эмбеддинги только хвоста: заполнители нумеруются по всему промпту,
        // так что из каждой модальности берутся ровно те строки, чьи слоты
        // попали в хвост (граница может резать блок картинки пополам —
        // точка возврата ставится по чанку GDN, а не по краю блока).
        let tail_media = media_rows_for(prompt_ids, inputs, prefix, l - prefix)?;
        // Deepstack (MOSS-Audio): позиции заполнителя по всему промпту — их
        // абсолютные места в KV; префилл хвоста возьмёт лишь свои.
        let ds_input = inputs.iter().find(|m| !m.deepstack.is_empty());
        if let Some(m) = ds_input {
            let positions: Vec<usize> = prompt_ids.iter().enumerate().filter(|(_, &t)| t == m.pad).map(|(i, _)| i).collect();
            if positions.len() != m.embeds.dims()[0] {
                return Err(PipelineError::Forward(format!(
                    "deepstack: {} заполнителей, а строк {}",
                    positions.len(),
                    m.embeds.dims()[0]
                )));
            }
            self.model.set_deepstack(Some(synaptix_llm_common::Deepstack { positions, rows: m.deepstack.clone() }));
        }
        struct ClearDeepstack<'a>(&'a synaptix_llm_common::DecoderModel, bool);
        impl Drop for ClearDeepstack<'_> {
            fn drop(&mut self) {
                if self.1 {
                    self.0.set_deepstack(None);
                }
            }
        }
        let _clear = ClearDeepstack(&self.model, ds_input.is_some());
        let tail_refs: Vec<(u32, &Tensor)> = tail_media.iter().map(|(p, t)| (*p, t)).collect();
        let emb = self.embed_with_media(&prompt_ids[prefix..], &tail_refs)?;
        // Префилл чанками, как в текстовом пути: пик активаций гибрида
        // растёт с длиной чанка, и single-shot по длинной истории с
        // картинкой упирался в OOM. `prepare_cfg` уже выровнял чанк по
        // границе GDN-скана (кратные 64 bit-exact к single-shot).
        let chunk = match cfg.prefill_batch {
            0 => l,
            n => n.max(1),
        };
        // Эксперты в RAM: кэш на карте под префилл уступает место
        // активациям чанка, под декод — забирает почти всё (как в текстовом
        // пути `generate_streaming_resume`; без этого кэш оставался на
        // минимуме и декод с картинкой шёл в 4 раза медленнее текста).
        self.model.fit_expert_cache(chunk.min(l - prefix));
        // Точка возврата — на границе, кратной CS=64 GDN-скана (см.
        // `generate_mtp_inner`): разрез посередине его чанка оставляет
        // состояние частичного чанка и расходится с непрерывным префиллом.
        let snap_at = if on_prefill.is_some() {
            // Не весь промпт: хоть один токен следующий ход обязан посчитать
            // ради логитов (`LlmKvSession::reusable`), и точку на длине,
            // кратной чанку, он отверг бы целиком — полный префилл заново.
            ((l - 1).min(resume_at.unwrap_or(l)) / GDN_CHUNK) * GDN_CHUNK
        } else {
            0
        };
        let mut off = prefix;
        let mut last_hidden = None;
        while off < l {
            // Stop посреди длинного префилла: между чанками, а не только
            // после первого токена (на 100k+ токенов префилл идёт минутами).
            if sink.interrupted() {
                return Err(PipelineError::Forward(synaptix_llm_common::INTERRUPTED.into()));
            }
            let mut end = (off + chunk).min(l);
            if snap_at > off && end > snap_at {
                end = snap_at;
            }
            let part = emb
                .narrow(1, off - prefix, end - off)
                .and_then(|t| t.contiguous())
                .map_err(|e| PipelineError::Forward(e.to_string()))?;
            let h = no_grad(|| self.model.forward_from_hidden_pos(&part, kv, prefill_pos))
                .map_err(|e| PipelineError::Forward(e.to_string()))?;
            last_hidden = Some(h);
            synaptix_llm_common::prefill_progress::add(end - off);
            off = end;
            // Снимок — до декода и с согласованными host/dev половинами
            // GDN-состояния (см. `generate_mtp_inner`).
            if off == snap_at && snap_at > prefix {
                if let Some(cb) = on_prefill.as_mut() {
                    self.model
                        .sync_decode_host_state(kv)
                        .map_err(|e| PipelineError::Forward(format!("prefix sync host: {e}")))?;
                    self.model
                        .sync_decode_dev_state(kv)
                        .map_err(|e| PipelineError::Forward(format!("prefix sync dev: {e}")))?;
                    cb(off, kv)?;
                }
            }
        }
        let hidden =
            last_hidden.ok_or_else(|| PipelineError::Forward("empty prefill".into()))?;
        let mut logits = self
            .model
            .head_at(&hidden, hidden.dims()[1] - 1)
            .map_err(|e| PipelineError::Forward(e.to_string()))?;
        let prefill_ms = t0.elapsed().as_millis();

        let mut out: Vec<u32> = Vec::with_capacity(cfg.max_new_tokens);
        // Декод device-шагом (слитые ядра, граф при резидентных экспертах):
        // слот KV — по токенам, позиция RoPE — со сдвигом холста.
        let device_decode = std::env::var("SYN_GRAPH_DECODE").as_deref() != Ok("0");
        if device_decode && self.graph_decode_supported() && kv.seq_len == l {
            let tok0 = sampler.sample(&logits).map_err(PipelineError::from)?;
            out.push(tok0);
            let cancelled = !sink.on_token(tok0);
            let rope_delta = match decode_pos {
                RopePositions::Shifted(d) => d,
                _ => 0,
            };
            self.model
                .sync_decode_host_state(kv)
                .map_err(|e| PipelineError::Forward(e.to_string()))?;
            self.model
                .sync_decode_dev_state(kv)
                .map_err(|e| PipelineError::Forward(e.to_string()))?;
            let decode_ms =
                self.decode_device_loop(kv, &mut out, l, rope_delta, &cfg, &eos, &mut sampler, sink, cancelled)?;
            let new_tokens = out.len();
            return Ok((out, GenerationStats { prompt_tokens: l, new_tokens, prefill_ms, decode_ms }));
        }
        let dec_t0 = std::time::Instant::now();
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
            logits = no_grad(|| self.model.forward_pos(&step, kv, decode_pos))
                .map_err(|e| PipelineError::Forward(e.to_string()))?;
        }
        let decode_ms = dec_t0.elapsed().as_millis();
        let new_tokens = out.len();
        Ok((
            out,
            GenerationStats {
                prompt_tokens: l,
                new_tokens,
                prefill_ms,
                decode_ms,
            },
        ))
    }

    /// Цикл device-декода (общий для текстового и медиа-пути): состояние
    /// шага, захват графа, когда шаг без выгрузок на хост (иначе прямые
    /// запуски — эксперты в RAM, `SYN_GRAPH_NOCAPTURE=1`), replay по токену.
    /// `out` уже держит первый токен (`tok0` на позиции `l`), `rope_delta` —
    /// сдвиг позиции RoPE после M-RoPE-промпта. Возвращает время декода.
    #[allow(clippy::too_many_arguments)]
    fn decode_device_loop(
        &self,
        kv: &mut synaptix_llm_common::KvCache,
        out: &mut Vec<u32>,
        l: usize,
        rope_delta: i64,
        gen_cfg: &GenerationConfig,
        eos: &std::collections::HashSet<u32>,
        sampler: &mut synaptix_llm_common::generate::TokenSampler,
        sink: &mut dyn StreamSink,
        cancelled: bool,
    ) -> Result<u128, PipelineError> {
        use synaptix_core::grad::no_grad;
        use synaptix_infer::graph_capture::GraphCapturer;
        use synaptix_infer::InferError;
        let ord = match self.model.device {
            Device::Cuda(o) => o,
            _ => return Err(PipelineError::Forward("device-декод требует CUDA".into())),
        };
        let tok0 = *out.first().ok_or_else(|| PipelineError::Forward("device-декод без первого токена".into()))?;
        let mut state = self
            .model
            .make_decode_state()
            .map_err(|e| PipelineError::Forward(e.to_string()))?;
        state.update_shifted(tok0, l as u32, rope_delta).map_err(|e| PipelineError::Forward(e.to_string()))?;
        let stream = synaptix_core::device::cuda::default_stream(ord)
            .map_err(|e| PipelineError::Forward(format!("stream: {e}")))?;

        // `SYN_GRAPH_NOCAPTURE=1` — тот же device-шаг без захвата графа:
        // прямые запуски на каждый токен, чтобы профиль по операциям
        // (`SYNAPTIX_LLM_PROF`, синхронизирует поток — под захватом нельзя)
        // видел слитый путь декода.
        self.model.fit_expert_cache(1);
        // Эксперты в RAM: один раз за загрузку поднять их на карту до старта
        // (первый ход на холодном кэше шёл в 4 раза медленнее); здесь, а не
        // на загрузке — свободная VRAM уже реальная (веса, MTP, KV на месте).
        self.model.warm_expert_cache();
        // Без захвата и при экспертах в RAM: слитый шаг читает top-k на хосте.
        let nocapture =
            std::env::var("SYN_GRAPH_NOCAPTURE").as_deref() == Ok("1") || !self.model.graph_decode_ready();
        let graph = if nocapture {
            None
        } else {
            let mut capturer = GraphCapturer::new(3);
            let graph = {
                let model = &self.model;
                let state_ref = &mut state;
                let kv_ref = &mut *kv;
                no_grad(|| {
                    capturer.capture_with(&stream, |_s| {
                        model
                            .forward_decode_dev(state_ref, kv_ref)
                            .map_err(|e| InferError::Other(e.to_string()))
                    })
                })
            }
            .map_err(|e| PipelineError::Forward(format!("graph capture: {e}")))?;
            let _ = graph.upload();

            // Восстановить S0: warmup+capture продвинули dev linear-state (не
            // идемпотентно), но host-векторы нетронуты → пере-сеять. KV full-слоёв
            // идемпотентен (slot L переписан tok0), восстановления не требует.
            self.model
                .sync_decode_dev_state(&mut *kv)
                .map_err(|e| PipelineError::Forward(e.to_string()))?;
            Some(graph)
        };

        // decode_ms измеряет ЧИСТЫЙ replay (steady-state throughput); capture —
        // одноразовая стоимость (warmup×3 + capture + instantiate), не в метрике.
        let mut cancelled = cancelled;
        let dec_t0 = std::time::Instant::now();
        // Replay-loop: обрабатываем out[len-1] на позиции L+len-1 (старт tok0@L),
        // каждый launch продвигает linear-state на один шаг.
        while !cancelled && out.len() < gen_cfg.max_new_tokens {
            let last = *out.last().unwrap();
            if eos.contains(&last) {
                break;
            }
            let pos = (l + out.len() - 1) as u32;
            if (pos as usize) >= kv.max_seq {
                break;
            }
            state.update_shifted(last, pos, rope_delta).map_err(|e| PipelineError::Forward(e.to_string()))?;
            match &graph {
                Some(g) => g
                    .launch()
                    .map_err(|e| PipelineError::Forward(format!("graph launch: {e:?}")))?,
                None => no_grad(|| self.model.forward_decode_dev(&mut state, kv))
                    .map_err(|e| PipelineError::Forward(e.to_string()))?,
            }
            stream
                .synchronize()
                .map_err(|e| PipelineError::Forward(format!("sync post-launch: {e:?}")))?;
            let tok = sampler.sample(&state.logits).map_err(PipelineError::from)?;
            out.push(tok);
            cancelled = !sink.on_token(tok);
        }
        let decode_ms = dec_t0.elapsed().as_millis();
        if synaptix_llm_common::profile::profiling() {
            let rep = synaptix_llm_common::profile::report();
            if !rep.is_empty() {
                eprintln!("[hybrid] этапы MoE:\n{rep}");
            }
            if let Some(c) = self.model.expert_cache_stats() {
                eprintln!(
                    "[hybrid] кэш экспертов: {} резидентов ({:.2} ГБ), попаданий {}, промахов {}, подкачано {} за {} мс",
                    c.resident,
                    c.bytes as f64 / (1u64 << 30) as f64,
                    c.hits,
                    c.misses,
                    c.fetched,
                    c.fetch_millis
                );
            }
        }
        kv.seq_len = (l + out.len() - 1).min(kv.max_seq);
        // graph-decode продвинул только device linear-state → вернуть в host, чтобы
        // следующий ход (prefix-KV-кэш) продолжил host-scan с верного состояния.
        self.model
            .sync_decode_host_state(kv)
            .map_err(|e| PipelineError::Forward(e.to_string()))?;
        Ok(decode_ms)
    }

    /// Размеры кэшей MTP-декода под контекст `ctx_tokens` и `max_new` токенов
    /// ответа: `(kv_max, mtp_cap)`. Вынесено, чтобы вызывающий мог аллоцировать
    /// кэши один раз на диалог и переиспользовать префикс между ходами
    /// ([`Self::generate_mtp_resume`]).
    pub fn mtp_cache_caps(&self, ctx_tokens: usize, max_new: usize) -> (usize, usize) {
        let kv_max = ctx_tokens.max(2);
        // mtp_kv растёт быстрее основного kv: +1 на draft и +1 на advance за шаг,
        // а rollback отклонённого драфта основного kv его не откатывает — до
        // 2×max_new_tokens сверх префилла. Выше RoPE-ёмкости MTP-модуля
        // аллоцировать нельзя — при исчерпании кэша decode доработает остаток
        // обычным путём.
        let cap = self.mtp.as_ref().map(|m| m.rope_capacity()).unwrap_or(kv_max);
        (kv_max, (kv_max + max_new + 2).min(cap))
    }

    /// Создать пару кэшей под MTP-декод (основной + кэш MTP-головы).
    pub fn make_mtp_caches(
        &self,
        ctx_tokens: usize,
        max_new: usize,
    ) -> Result<(synaptix_llm_common::KvCache, synaptix_llm_common::KvCache), PipelineError> {
        let mtp = self
            .mtp
            .as_ref()
            .ok_or_else(|| PipelineError::Model("MTP-голова не загружена".into()))?;
        let (kv_max, mtp_cap) = self.mtp_cache_caps(ctx_tokens, max_new);
        let kv = self
            .model
            .make_kv_cache(1, kv_max)
            .map_err(|e| PipelineError::Forward(e.to_string()))?;
        let mtp_kv = mtp
            .make_kv_cache(1, mtp_cap)
            .map_err(|e| PipelineError::Forward(e.to_string()))?;
        Ok((kv, mtp_kv))
    }

    pub fn generate_mtp(
        &self,
        prompt_ids: &[u32],
        gen_cfg: GenerationConfig,
        sink: &mut dyn StreamSink,
    ) -> Result<(Vec<u32>, GenerationStats, MtpStats), PipelineError> {
        let (mut kv, mut mtp_kv) = self.mtp_caches_for(prompt_ids, &gen_cfg)?;
        self.generate_mtp_inner(&mut kv, &mut mtp_kv, prompt_ids, gen_cfg, sink, false, None, None)
    }

    pub fn generate_mtp_with_graph(
        &self,
        prompt_ids: &[u32],
        gen_cfg: GenerationConfig,
        sink: &mut dyn StreamSink,
    ) -> Result<(Vec<u32>, GenerationStats, MtpStats), PipelineError> {
        let use_graph = self.mtp_graph_supported();
        let (mut kv, mut mtp_kv) = self.mtp_caches_for(prompt_ids, &gen_cfg)?;
        self.generate_mtp_inner(&mut kv, &mut mtp_kv, prompt_ids, gen_cfg, sink, use_graph, None, None)
    }

    /// MTP-декод по ГОТОВЫМ кэшам: префилл стартует с `kv.seq_len`, то есть
    /// история, уже посчитанная на прошлом ходу, не считается заново
    /// (префикс-KV). Вызывающий отвечает за то, что `prompt_ids[..kv.seq_len]`
    /// — ровно те токены, что лежат в кэше, а linear-состояние GDN
    /// восстановлено на эту же границу (см. `KvCache::snapshot_linear_full`).
    ///
    /// `on_prefill` зовётся сразу после префилла — там вызывающий снимает новую
    /// точку возврата (снапшот GDN + позицию `mtp_kv`), пока декод её не
    /// продвинул. `resume_at` — не ставить её дальше этой позиции промпта
    /// (конец истории перед приглашением к ответу): следующий промпт может
    /// разойтись с этим сразу за историей.
    pub fn generate_mtp_resume(
        &self,
        kv: &mut synaptix_llm_common::KvCache,
        mtp_kv: &mut synaptix_llm_common::KvCache,
        prompt_ids: &[u32],
        gen_cfg: GenerationConfig,
        sink: &mut dyn StreamSink,
        resume_at: Option<usize>,
        on_prefill: &mut dyn FnMut(
            usize,
            &synaptix_llm_common::KvCache,
            &synaptix_llm_common::KvCache,
        ) -> Result<(), PipelineError>,
    ) -> Result<(Vec<u32>, GenerationStats, MtpStats), PipelineError> {
        let use_graph = self.mtp_graph_supported();
        self.generate_mtp_inner(kv, mtp_kv, prompt_ids, gen_cfg, sink, use_graph, resume_at, Some(on_prefill))
    }

    fn mtp_caches_for(
        &self,
        prompt_ids: &[u32],
        cfg: &GenerationConfig,
    ) -> Result<(synaptix_llm_common::KvCache, synaptix_llm_common::KvCache), PipelineError> {
        let ctx = cfg
            .max_seq
            .unwrap_or(prompt_ids.len() + cfg.max_new_tokens + 2);
        self.make_mtp_caches(ctx, cfg.max_new_tokens)
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_mtp_inner(
        &self,
        mut kv: &mut synaptix_llm_common::KvCache,
        mut mtp_kv: &mut synaptix_llm_common::KvCache,
        prompt_ids: &[u32],
        gen_cfg: GenerationConfig,
        sink: &mut dyn StreamSink,
        use_graph: bool,
        resume_at: Option<usize>,
        mut on_prefill: Option<
            &mut dyn FnMut(
                usize,
                &synaptix_llm_common::KvCache,
                &synaptix_llm_common::KvCache,
            ) -> Result<(), PipelineError>,
        >,
    ) -> Result<(Vec<u32>, GenerationStats, MtpStats), PipelineError> {
        use synaptix_core::grad::no_grad;
        use synaptix_core::tensor::Tensor;

        let Some(mtp) = self.mtp.as_ref() else {
            return Err(PipelineError::Model("MTP-голова не загружена".into()));
        };
        if prompt_ids.is_empty() {
            return Err(PipelineError::Tokenize("empty prompt".into()));
        }
        let cfg = self.prepare_cfg(gen_cfg);
        let stochastic = cfg.temperature > 0.0;
        let device = self.model.device;
        let prompt = self.maybe_prepend_bos(prompt_ids);
        let l = prompt.len();
        let eos = synaptix_llm_common::generate::eos_set(&cfg);
        if l > kv.max_seq {
            return Err(PipelineError::Forward(format!(
                "промпт {l} ток не влезает в KV-кэш на {} ток",
                kv.max_seq
            )));
        }

        let argmax = |t: &Tensor| -> Result<u32, PipelineError> {
            let v = t
                .to_dtype(synaptix_core::dtype::DType::F32)
                .and_then(|x| x.flatten_all())
                .and_then(|x| x.to_vec1::<f32>())
                .map_err(|e| PipelineError::Forward(e.to_string()))?;
            // NaN не выигрывает и не «залипает» в первой позиции: раньше
            // `v[0] = NaN` делал ответом токен 0 при любых логитах.
            v.iter()
                .enumerate()
                .filter(|(_, x)| !x.is_nan())
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map(|(i, _)| i as u32)
                .ok_or_else(|| PipelineError::Forward("все логиты NaN".into()))
        };

        let t0 = std::time::Instant::now();
        let chunk = match cfg.prefill_batch {
            0 => l,
            n => n.max(1),
        };
        let mut hidden = None;
        // Префикс-KV: всё до `kv.seq_len` уже посчитано на прошлом ходу.
        // Минус один токен — логиты нужно получить хотя бы из одного forward'а.
        let prefix = kv.seq_len.min(l.saturating_sub(1));
        kv.seq_len = prefix;
        let mut off = prefix;
        // Точку возврата для следующего хода ставим на границу, КРАТНУЮ CS=64
        // GDN-скана: разрез посередине его внутреннего чанка оставляет
        // состояние частичного чанка и расходится с непрерывным префиллом
        // (проверено `prefill_chunk_divergence`: 64/128/256 — bit-exact,
        // 47/73/100 — нет). Поэтому хвост промпта после последней кратной
        // границы в кэш-точку не входит и на следующем ходу считается заново.
        let snap_at = if on_prefill.is_some() {
            // Не весь промпт: хоть один токен следующий ход обязан посчитать
            // ради логитов (`LlmKvSession::reusable`), и точку на длине,
            // кратной чанку, он отверг бы целиком — полный префилл заново.
            ((l - 1).min(resume_at.unwrap_or(l)) / GDN_CHUNK) * GDN_CHUNK
        } else {
            0
        };
        trace_prefill_mem(device, off, l);
        while off < l {
            // Stop посреди длинного префилла: между чанками, а не только
            // после первого токена (на 100k+ токенов префилл идёт минутами).
            if sink.interrupted() {
                return Err(PipelineError::Forward(synaptix_llm_common::INTERRUPTED.into()));
            }
            let mut end = (off + chunk).min(l);
            if snap_at > off && end > snap_at {
                end = snap_at;
            }
            let part = Tensor::from_vec(
                prompt[off..end].to_vec(),
                vec![1usize, end - off],
                device,
            )
            .map_err(|e| PipelineError::Forward(e.to_string()))?;
            let h = no_grad(|| self.model.forward_trunk(&part, &mut kv))
                .map_err(|e| PipelineError::Forward(e.to_string()))?;
            let n = end - off;
            let adv = if end < l { n } else { n - 1 };
            if adv > 0 {
                let hs = h
                    .narrow(1, 0, adv)
                    .map_err(|e| PipelineError::Forward(e.to_string()))?;
                let shifted = Tensor::from_vec(
                    prompt[off + 1..off + 1 + adv].to_vec(),
                    vec![1usize, adv],
                    device,
                )
                .map_err(|e| PipelineError::Forward(e.to_string()))?;
                no_grad(|| mtp.advance(&self.model, &hs, &shifted, &mut mtp_kv))
                    .map_err(|e| PipelineError::Forward(format!("mtp prefill: {e}")))?;
            }
            hidden = Some(h);
            synaptix_llm_common::prefill_progress::add(end - off);
            off = end;
            trace_prefill_mem(device, off, l);
            // Точка возврата снимается ЗДЕСЬ, до декода: он продвинет и kv, и
            // linear-состояние, и mtp_kv. Перед снимком выравниваем host и dev
            // половины GDN-состояния: префилл живёт в dev-зеркалах, а
            // `sync_decode_dev_state` перед декодом пересеивает их из host —
            // снимок обязан застать обе половины согласованными, иначе
            // восстановление на следующем ходу подсунет декоду устаревший host.
            // Round-trip f16→f32→f16 точный, поэтому на сам префилл не влияет.
            if off == snap_at && snap_at > 0 {
                if let Some(cb) = on_prefill.as_mut() {
                    self.model
                        .sync_decode_host_state(kv)
                        .map_err(|e| PipelineError::Forward(format!("prefix sync host: {e}")))?;
                    self.model
                        .sync_decode_dev_state(kv)
                        .map_err(|e| PipelineError::Forward(format!("prefix sync dev: {e}")))?;
                    cb(off, kv, mtp_kv)?;
                }
            }
        }
        let hidden = hidden.ok_or_else(|| PipelineError::Forward("prefill: пустой промпт".into()))?;
        let last = hidden.dims()[1] - 1;
        let mut h_prev = hidden
            .narrow(1, last, 1)
            .map_err(|e| PipelineError::Forward(e.to_string()))?;
        let mut sampler = synaptix_llm_common::generate::TokenSampler::new(&cfg, &prompt);
        let head0 = self
            .model
            .head_at(&hidden, last)
            .map_err(|e| PipelineError::Forward(e.to_string()))?;
        let first = if stochastic {
            sampler.sample(&head0).map_err(PipelineError::from)?
        } else {
            argmax(&head0)?
        };
        let prefill_ms = t0.elapsed().as_millis();

        let mut out: Vec<u32> = vec![first];
        let mut cancelled = !sink.on_token(first);
        let mut cur = first;
        // Истинные токены сразу за `cur`, уже отданные наружу, но ещё не
        // проведённые через ствол (шаг с отвергнутым черновиком откатывается
        // целиком — GDN-состояние посередине шага не снять).
        let mut known: Vec<u32> = Vec::new();
        let mut stats = MtpStats::default();
        // Токенов в шаге сверки: `cur` и до `depth` черновиков. Шаг ствола на
        // длинном контексте стоит одинаково, сколько бы токенов он ни сверял,
        // поэтому за ним идёт цепочка: первый черновик голова строит по
        // скрытому состоянию ствола, следующие — по собственному (замер
        // Qwen3.8-27B: первый принимается в 79–90 %, второй следом — в 69–79 %).
        let t_step = match self.mtp_depth.load(std::sync::atomic::Ordering::Relaxed) {
            0 => mtp_depth(),
            n => n.clamp(1, MTP_DEPTH_MAX),
        } + 1;

        let mut graph_ctx = if use_graph {
            Some(self.build_mtp_graph(&mut kv, t_step)?)
        } else {
            None
        };

        let mut snap_buf = kv
            .alloc_linear_snapshot()
            .map_err(|e| PipelineError::Forward(e.to_string()))?;

        let one = |t: u32| -> Result<Tensor, PipelineError> {
            Tensor::from_vec(vec![t], vec![1usize, 1], device).map_err(|e| PipelineError::Forward(e.to_string()))
        };
        // Запись `j` кэша головы — пара (скрытое состояние позиции `j`, токен
        // позиции `j + 1`); `mtp_next` — первая ещё не внесённая. Перед шагом
        // без отложенных токенов она равна `pos − 1`: её вносит сам черновик.
        let mut mtp_next = kv.seq_len.saturating_sub(1);
        let mut mprof = MtpProf::new(device);
        let dec_t0 = std::time::Instant::now();
        while !cancelled && out.len() < cfg.max_new_tokens && !eos.contains(&cur) {
            let pos = kv.seq_len;
            // Кэш ствола или головы исчерпан — остаток дорабатывается обычным
            // авторегрессионным декодом на основном kv, голову больше не трогаем.
            if pos + t_step > kv.max_seq || mtp_kv.seq_len + t_step > mtp_kv.max_seq {
                // Отложенные токены уже отданы, но в kv не проведены —
                // прогоняем `[cur, …]` без повторной выдачи.
                if !known.is_empty() {
                    if pos + 1 + known.len() > kv.max_seq {
                        break;
                    }
                    let mut ids = vec![cur];
                    ids.extend_from_slice(&known);
                    let n = ids.len();
                    let chunk = Tensor::from_vec(ids, vec![1usize, n], device)
                        .map_err(|e| PipelineError::Forward(e.to_string()))?;
                    let _ = no_grad(|| self.model.forward(&chunk, &mut kv))
                        .map_err(|e| PipelineError::Forward(e.to_string()))?;
                    cur = *known.last().unwrap();
                    known.clear();
                }
                while !cancelled && out.len() < cfg.max_new_tokens && !eos.contains(&cur) {
                    if kv.seq_len >= kv.max_seq {
                        break;
                    }
                    let t = one(cur)?;
                    let logits = no_grad(|| self.model.forward(&t, &mut kv))
                        .map_err(|e| PipelineError::Forward(e.to_string()))?;
                    let tok = if stochastic {
                        sampler.sample(&logits).map_err(PipelineError::from)?
                    } else {
                        argmax(&logits)?
                    };
                    out.push(tok);
                    cancelled = !sink.on_token(tok);
                    cur = tok;
                }
                break;
            }

            // ── Состав шага: `cur`, отложенные токены, черновики до `t_step`.
            let n_known = known.len();
            let mut toks: Vec<u32> = Vec::with_capacity(t_step);
            toks.push(cur);
            toks.extend_from_slice(&known);
            let mut draft_q: Vec<Option<Vec<f32>>> = Vec::new();
            if toks.len() < t_step {
                // Первый черновик — по скрытому состоянию ствола: `h_prev` —
                // позиция перед последним известным токеном.
                mprof.begin();
                let next = one(*toks.last().unwrap())?;
                let (dl, mut h_mtp) = no_grad(|| mtp.draft_logits_h(&self.model, &h_prev, &next, &mut mtp_kv))
                    .map_err(|e| PipelineError::Forward(format!("mtp draft: {e}")))?;
                mtp_next += 1;
                mprof.end("draft");
                mprof.begin();
                let (d, q) = mtp_pick_draft(stochastic, &mut sampler, &dl, &argmax)?;
                mprof.end("draft_sample");
                toks.push(d);
                draft_q.push(q);
                stats.drafted += 1;
                // Дальше — цепочкой по состоянию самой головы; её записи в кэш
                // черновые и после шага снимаются.
                let keep = mtp_kv.seq_len;
                while toks.len() < t_step {
                    mprof.begin();
                    let next = one(*toks.last().unwrap())?;
                    let (dl, h) = no_grad(|| mtp.draft_logits_h(&self.model, &h_mtp, &next, &mut mtp_kv))
                        .map_err(|e| PipelineError::Forward(format!("mtp chain: {e}")))?;
                    mprof.end("draft");
                    mprof.begin();
                    let (d, q) = mtp_pick_draft(stochastic, &mut sampler, &dl, &argmax)?;
                    mprof.end("draft_sample");
                    toks.push(d);
                    draft_q.push(q);
                    h_mtp = h;
                    stats.drafted += 1;
                }
                mtp_kv.seq_len = keep;
            }
            let has_draft = toks.len() > 1 + n_known;
            stats.steps += 1;

            if has_draft {
                mprof.begin();
                kv.save_linear_into(&mut snap_buf)
                    .map_err(|e| PipelineError::Forward(e.to_string()))?;
                mprof.end("snapshot");
            }

            mprof.begin();
            let step = match graph_ctx.as_mut() {
                Some(g) => g.run(&mut kv, &toks, pos as u32)?,
                None => self.verify_plain(&mut kv, &toks, device)?,
            };
            mprof.end("verify");

            // ── Разбор: истинный токен после входа `i − 1` дают его логиты.
            mprof.begin();
            let mut truth: Vec<u32> = known.clone();
            let mut n_ok = 1 + n_known;
            let mut stop = false;
            for i in (1 + n_known)..t_step {
                let q = draft_q[i - 1 - n_known].take();
                let (tok, ok) = mtp_decide(stochastic, &mut sampler, &step.logits[i - 1], Some((toks[i], q)), &argmax)?;
                out.push(tok);
                cancelled = !sink.on_token(tok);
                truth.push(tok);
                if cancelled || eos.contains(&tok) || out.len() >= cfg.max_new_tokens {
                    stop = true;
                    break;
                }
                if !ok {
                    break;
                }
                stats.accepted += 1;
                n_ok += 1;
            }
            mprof.end("accept_sample");
            if stop {
                cur = *truth.last().unwrap();
                break;
            }

            // ── Кэш головы: записи позиций с верным входом. Последнюю из
            // них при отказе вносит черновик следующего шага.
            mprof.begin();
            let upto = if n_ok == t_step { pos + t_step - 1 } else { pos + n_ok - 1 };
            while mtp_next < upto {
                let j = mtp_next - pos;
                let fill = one(truth[j])?;
                no_grad(|| mtp.advance(&self.model, &step.hidden[j], &fill, &mut mtp_kv))
                    .map_err(|e| PipelineError::Forward(format!("mtp advance: {e}")))?;
                mtp_next += 1;
            }
            mprof.end("advance");

            if n_ok == t_step {
                // Все входы верны — состояние ствола годно; ещё один токен
                // дают логиты последней позиции.
                mprof.begin();
                let (c, _) = mtp_decide(stochastic, &mut sampler, &step.logits[t_step - 1], None, &argmax)?;
                mprof.end("emit_sample");
                out.push(c);
                cancelled = !sink.on_token(c);
                h_prev = step.hidden[t_step - 1].clone();
                cur = c;
                known.clear();
            } else {
                mprof.begin();
                kv.restore_linear(&snap_buf)
                    .map_err(|e| PipelineError::Forward(e.to_string()))?;
                kv.seq_len = pos;
                mprof.end("restore");
                h_prev = step.hidden[n_ok - 1].clone();
                known = truth;
            }
        }
        let decode_ms = dec_t0.elapsed().as_millis();
        mprof.report();
        if std::env::var_os("SYN_MTP_PROF").is_some() {
            eprintln!(
                "[MTP] шаг на {t_step} ток.: шагов {}, черновиков {}, принято {} ({:.0}%), {:.2} ток/шаг",
                stats.steps,
                stats.drafted,
                stats.accepted,
                100.0 * stats.acceptance(),
                out.len() as f32 / stats.steps.max(1) as f32
            );
        }

        let stats_gen = GenerationStats {
            prompt_tokens: l,
            new_tokens: out.len(),
            prefill_ms,
            decode_ms,
        };
        Ok((out, stats_gen, stats))
    }

    pub fn encode(&self, prompt: &str) -> Result<Vec<u32>, PipelineError> {
        let enc = self
            .tokenizer
            .encode(prompt, false)
            .map_err(|e| PipelineError::Tokenize(e.to_string()))?;
        Ok(enc.ids.clone())
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, PipelineError> {
        self.tokenizer
            .decode(ids, true)
            .map_err(|e| PipelineError::Tokenize(e.to_string()))
    }

    /// Промпт в том виде, в каком его видит движок (с BOS, если модель его
    /// добавляет) — вызывающему нужен именно он, чтобы сравнивать префиксы.
    pub fn maybe_prepend_bos(&self, prompt_ids: &[u32]) -> Vec<u32> {
        match self.config.bos_token_id {
            Some(bos) if self.add_bos && prompt_ids.first() != Some(&bos) => {
                let mut v = Vec::with_capacity(prompt_ids.len() + 1);
                v.push(bos);
                v.extend_from_slice(prompt_ids);
                v
            }
            _ => prompt_ids.to_vec(),
        }
    }

    fn prepare_cfg(&self, mut cfg: GenerationConfig) -> GenerationConfig {
        if cfg.eos_token_id.is_none() && cfg.eos_token_ids.is_empty() {
            cfg.eos_token_ids = self.config.eos_ids();
        }
        cfg.prefill_batch = effective_prefill_chunk(cfg.prefill_batch);
        cfg
    }

    pub fn generate(
        &self,
        prompt_ids: &[u32],
        gen_cfg: GenerationConfig,
    ) -> Result<(Vec<u32>, GenerationStats), PipelineError> {
        if prompt_ids.is_empty() {
            return Err(PipelineError::Tokenize("empty prompt".into()));
        }
        let prompt = self.maybe_prepend_bos(prompt_ids);
        let cfg = self.prepare_cfg(gen_cfg);
        synaptix_llm_common::generate::generate(&self.model, &prompt, &cfg)
            .map_err(PipelineError::from)
    }

    pub fn generate_streaming(
        &self,
        prompt_ids: &[u32],
        gen_cfg: GenerationConfig,
        sink: &mut dyn StreamSink,
    ) -> Result<(Vec<u32>, GenerationStats), PipelineError> {
        if prompt_ids.is_empty() {
            return Err(PipelineError::Tokenize("empty prompt".into()));
        }
        let prompt = self.maybe_prepend_bos(prompt_ids);
        let cfg = self.prepare_cfg(gen_cfg);
        synaptix_llm_common::generate::generate_streaming(&self.model, &prompt, &cfg, sink)
            .map_err(PipelineError::from)
    }

    pub fn generate_streaming_resume(
        &self,
        kv: &mut synaptix_llm_common::KvCache,
        prompt_ids: &[u32],
        gen_cfg: GenerationConfig,
        sink: &mut dyn StreamSink,
    ) -> Result<(Vec<u32>, GenerationStats), PipelineError> {
        if prompt_ids.is_empty() {
            return Err(PipelineError::Tokenize("empty prompt".into()));
        }
        let cfg = self.prepare_cfg(gen_cfg);
        synaptix_llm_common::generate::generate_streaming_resume(&self.model, kv, prompt_ids, &cfg, sink)
            .map_err(PipelineError::from)
    }

    pub fn generate_text(
        &self,
        prompt: &str,
        gen_cfg: GenerationConfig,
    ) -> Result<(String, GenerationStats), PipelineError> {
        let ids = self.encode(prompt)?;
        let (new_ids, stats) = self.generate(&ids, gen_cfg)?;
        let text = self.decode(&new_ids)?;
        Ok((text, stats))
    }

    /// CUDA-graph decode для гибрида (linear + full слои). Prefill — обычный
    /// батч-forward (host-scan для linear строит host-состояние + device KV).
    /// Затем device-зеркала linear-state сеются из host (S0); warmup+capture
    /// одного `forward_decode_dev` (продвигает dev-state, т.к. рекуррентность НЕ
    /// идемпотентна — но host-векторы не тронуты); dev-state восстанавливается в
    /// S0 пере-сеянием; replay-loop обрабатывает токены начиная с tok0@L (по
    /// одному advance state за launch). Greedy совпадает с [`Self::generate`] с
    /// точностью до F16-compute. Требует CUDA-устройство, **compute=F16** (ядра
    /// linear-decode F16-нативные) и не-FP8 KV.
    pub fn generate_with_graph(
        &self,
        prompt_ids: &[u32],
        gen_cfg: GenerationConfig,
    ) -> Result<(Vec<u32>, GenerationStats), PipelineError> {
        let mut noop = |_: u32| true;
        self.generate_with_graph_streaming(prompt_ids, gen_cfg, &mut noop)
    }

    pub fn generate_with_graph_streaming(
        &self,
        prompt_ids: &[u32],
        gen_cfg: GenerationConfig,
        sink: &mut dyn StreamSink,
    ) -> Result<(Vec<u32>, GenerationStats), PipelineError> {
        let prompt = self.maybe_prepend_bos(prompt_ids);
        let kv_max = gen_cfg.max_seq.unwrap_or(prompt.len() + gen_cfg.max_new_tokens);
        let mut kv = self
            .model
            .make_kv_cache(1, kv_max)
            .map_err(|e| PipelineError::Forward(e.to_string()))?;
        self.generate_with_graph_resume(&mut kv, &prompt, gen_cfg, sink)
    }

    /// Как [`Self::generate_with_graph_streaming`], но prefill стартует с `kv.seq_len`
    /// (prefix-KV-кэш). После decode синкает device→host linear-состояние, чтобы
    /// следующий ход продолжил host-scan корректно. `prompt_ids` — уже с BOS (если
    /// нужен): caller отвечает за совпадение с кэшированным префиксом.
    pub fn generate_with_graph_resume(
        &self,
        kv: &mut synaptix_llm_common::KvCache,
        prompt_ids: &[u32],
        gen_cfg: GenerationConfig,
        sink: &mut dyn StreamSink,
    ) -> Result<(Vec<u32>, GenerationStats), PipelineError> {
        use synaptix_core::grad::no_grad;
        use synaptix_infer::graph_capture::GraphCapturer;
        use synaptix_infer::InferError;

        if prompt_ids.is_empty() {
            return Err(PipelineError::Tokenize("empty prompt".into()));
        }
        if self.model.dtype != DType::F16 {
            return Err(PipelineError::Forward(format!(
                "generate_with_graph: linear-decode ядра требуют compute=F16, получено {:?}",
                self.model.dtype
            )));
        }
        let device = self.model.device;
        let ord = match device {
            Device::Cuda(o) => o,
            _ => return Err(PipelineError::Forward("generate_with_graph requires CUDA device".into())),
        };
        let l = prompt_ids.len();
        let gen_cfg = self.prepare_cfg(gen_cfg);
        let eos = synaptix_llm_common::generate::eos_set(&gen_cfg);
        let mut sampler = synaptix_llm_common::generate::TokenSampler::new(&gen_cfg, prompt_ids);
        let prefix = kv.seq_len.min(l.saturating_sub(1));
        kv.seq_len = prefix;

        // Prefill хвоста prompt_ids[prefix..] чанками: device chunked-scan для linear
        // + device KV для full. Чанкуем, чтобы ограничить пик памяти (буферы scan-
        // оркестратора и активации растут с длиной чанка, а не всего промпта) —
        // иначе длинный первый prefill упирается в VRAM. Стейт linear/conv и KV
        // переносятся между чанками внутри одного `kv`. Берём логиты последнего чанка.
        let suffix = &prompt_ids[prefix..];
        // prepare_cfg гарантирует prefill_batch > 0 и кратность 64 (границы
        // чанков на не-кратных CS=64 позициях ломают состояние GDN-скана; на
        // кратных чанкование bit-exact к single-shot — prefill_chunk_divergence).
        let chunk = if gen_cfg.prefill_batch > 0 {
            gen_cfg.prefill_batch
        } else {
            suffix.len().max(1)
        };
        // Эксперты в RAM: кэш на карте под префилл уступает место активациям
        // чанка, под декод — забирает почти всё (без этого device-шаг с
        // кэшем шёл на минимальной ёмкости: 300 резидентов и 75 % промахов).
        self.model.fit_expert_cache(chunk.min(suffix.len().max(1)));
        let t0 = std::time::Instant::now();
        let mut logits_opt = None;
        let mut off = 0usize;
        while off < suffix.len() {
            // Stop посреди длинного префилла: между чанками, а не только
            // после первого токена (на 100k+ токенов префилл идёт минутами).
            if sink.interrupted() {
                return Err(PipelineError::Forward(synaptix_llm_common::INTERRUPTED.into()));
            }
            let end = (off + chunk).min(suffix.len());
            let part = Tensor::from_vec(suffix[off..end].to_vec(), vec![1usize, end - off], device)
                .map_err(|e| PipelineError::Forward(e.to_string()))?;
            let lg = no_grad(|| self.model.forward(&part, kv))
                .map_err(|e| PipelineError::Forward(e.to_string()))?;
            logits_opt = Some(lg);
            synaptix_llm_common::prefill_progress::add(end - off);
            off = end;
        }
        let logits = logits_opt.ok_or_else(|| PipelineError::Forward("empty prefill suffix".into()))?;
        let prefill_ms = t0.elapsed().as_millis();

        let mut out: Vec<u32> = Vec::with_capacity(gen_cfg.max_new_tokens);
        let tok0 = sampler.sample(&logits).map_err(PipelineError::from)?;
        out.push(tok0);
        let mut cancelled = !sink.on_token(tok0);

        // Prefill держит linear-state device-резидентным (без per-chunk host
        // round-trip). Обновляем host из dev ОДИН раз — для decode-handoff и
        // continuation. No-op, если prefill не шёл (dev=None) → dev засеется
        // из host ниже.
        self.model
            .sync_decode_host_state(&mut *kv)
            .map_err(|e| PipelineError::Forward(e.to_string()))?;
        // Засеять device-зеркала linear-state из host (post-prefill S0).
        self.model
            .sync_decode_dev_state(&mut *kv)
            .map_err(|e| PipelineError::Forward(e.to_string()))?;

        let decode_ms =
            self.decode_device_loop(kv, &mut out, l, 0, &gen_cfg, &eos, &mut sampler, sink, cancelled)?;

        let stats = GenerationStats {
            prompt_tokens: l,
            new_tokens: out.len(),
            prefill_ms,
            decode_ms,
        };
        Ok((out, stats))
    }
}


struct VerifyStep {
    /// Логиты и скрытые состояния ствола по позициям шага.
    logits: Vec<synaptix_core::tensor::Tensor>,
    hidden: Vec<synaptix_core::tensor::Tensor>,
}

/// Черновиков на шаг сверки MTP: `SYN_MTP_DEPTH` (1…3), по умолчанию 1.
///
/// Глубина 2 даёт 2.1 токена на шаг вместо 1.65 (Qwen3.8-27B: +11 % на
/// коротком контексте, больше — на длинном, где шаг упирается в шину), но
/// текст ответа с глубиной 1 совпадает не токен в токен: многострочные ядра
/// считают строку шага чуть по-разному в зависимости от числа строк, и на
/// токенах с почти равными кандидатами выбор расходится (та же природа, что у
/// расхождения шага на два токена с однотокенным декодом). Поэтому глубже
/// единицы — только явным выбором.
pub fn mtp_depth() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("SYN_MTP_DEPTH").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1).clamp(1, MTP_DEPTH_MAX)
    })
}

/// Предел глубины цепочки черновиков (шаг сверки — до четырёх токенов).
pub const MTP_DEPTH_MAX: usize = 3;

type ArgmaxFn<'a> = &'a dyn Fn(&synaptix_core::tensor::Tensor) -> Result<u32, PipelineError>;

/// Черновой токен по логитам головы: жадно — максимум, иначе — выборка из
/// распределения головы (оно же — предложение для спекулятивной выборки).
fn mtp_pick_draft(
    stochastic: bool,
    sampler: &mut synaptix_llm_common::generate::TokenSampler,
    logits: &synaptix_core::tensor::Tensor,
    argmax: ArgmaxFn,
) -> Result<(u32, Option<Vec<f32>>), PipelineError> {
    if !stochastic {
        return Ok((argmax(logits)?, None));
    }
    let q = sampler.probs(logits).map_err(PipelineError::from)?;
    let t = sampler.sample_from_probs(&q);
    Ok((t, Some(q)))
}

/// Истинный токен по логитам ствола и судьба черновика на этом месте.
/// Жадно — максимум и сравнение. С выборкой — спекулятивная выборка: черновик
/// из `q` принимается с вероятностью `min(1, p/q)`, иначе токен берётся из
/// остатка `max(p − q, 0)` — распределение выхода в точности `p`.
fn mtp_decide(
    stochastic: bool,
    sampler: &mut synaptix_llm_common::generate::TokenSampler,
    logits: &synaptix_core::tensor::Tensor,
    draft: Option<(u32, Option<Vec<f32>>)>,
    argmax: ArgmaxFn,
) -> Result<(u32, bool), PipelineError> {
    if !stochastic {
        let a = argmax(logits)?;
        // `SYN_MTP_MARGIN=1`: отрыв выбранного токена от второго — видно, где
        // ответ держится на округлении (сверка ходов разной глубины).
        if std::env::var_os("SYN_MTP_MARGIN").is_some() {
            if let Ok(v) = logits
                .to_dtype(synaptix_core::dtype::DType::F32)
                .and_then(|x| x.flatten_all())
                .and_then(|x| x.to_vec1::<f32>())
            {
                let top = v[a as usize];
                let second = v.iter().enumerate().filter(|(i, _)| *i != a as usize).map(|(_, x)| *x).fold(f32::NEG_INFINITY, f32::max);
                eprintln!("[MTP_MARGIN] {a} {:.4}", top - second);
            }
        }
        sampler.commit(a);
        return Ok((a, draft.is_some_and(|(d, _)| d == a)));
    }
    let Some((d, q)) = draft else {
        return Ok((sampler.sample(logits).map_err(PipelineError::from)?, false));
    };
    let p = sampler.probs(logits).map_err(PipelineError::from)?;
    let (tok, ok) = match q {
        Some(q) => {
            let idx = d as usize;
            let qi = q.get(idx).copied().unwrap_or(0.0);
            let pi = p.get(idx).copied().unwrap_or(0.0);
            let ratio = if qi > 0.0 { (pi / qi).min(1.0) } else { 0.0 };
            if sampler.uniform() < ratio {
                (d, true)
            } else {
                let mut resid: Vec<f32> = p.iter().zip(q.iter()).map(|(pv, qv)| (pv - qv).max(0.0)).collect();
                let sum: f32 = resid.iter().sum();
                if sum > 0.0 {
                    for x in resid.iter_mut() {
                        *x /= sum;
                    }
                    (sampler.sample_from_probs(&resid), false)
                } else {
                    (sampler.sample_from_probs(&p), false)
                }
            }
        }
        None => {
            let t = sampler.sample_from_probs(&p);
            (t, t == d)
        }
    };
    sampler.commit(tok);
    Ok((tok, ok))
}

/// Пофазный профиль MTP-цикла (SYN_MTP_PROF=1): draft / snapshot / verify /
/// sample / advance / restore, с device-sync на границах фаз. Перф-инструмент,
/// в проде выключен (env не выставлен → нулевые накладные).
struct MtpProf {
    on: bool,
    ord: Option<usize>,
    t0: std::time::Instant,
    acc: std::collections::BTreeMap<&'static str, (f64, u64)>,
}

impl MtpProf {
    fn new(device: Device) -> Self {
        let on = std::env::var("SYN_MTP_PROF").as_deref() == Ok("1");
        let ord = match device {
            Device::Cuda(o) if on => Some(o),
            _ => None,
        };
        Self { on, ord, t0: std::time::Instant::now(), acc: Default::default() }
    }

    fn sync(&self) {
        if let Some(o) = self.ord {
            let _ = synaptix_core::device::cuda::synchronize(o);
        }
    }

    fn begin(&mut self) {
        if !self.on {
            return;
        }
        self.sync();
        self.t0 = std::time::Instant::now();
    }

    fn end(&mut self, name: &'static str) {
        if !self.on {
            return;
        }
        self.sync();
        let dt = self.t0.elapsed().as_secs_f64() * 1000.0;
        let e = self.acc.entry(name).or_insert((0.0, 0));
        e.0 += dt;
        e.1 += 1;
    }

    fn report(&self) {
        if !self.on {
            return;
        }
        let total: f64 = self.acc.values().map(|(t, _)| t).sum();
        let mut lines: Vec<_> = self.acc.iter().collect();
        lines.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
        eprintln!("=== MTP loop breakdown (synced, {total:.1} ms) ===");
        for (k, (t, c)) in lines {
            eprintln!(
                "  {k:12} {t:9.2} ms  {:5.1}%  ({c} шагов, {:.3} ms/шаг)",
                100.0 * t / total.max(1e-9),
                t / *c as f64
            );
        }
    }
}

pub struct MtpGraph {
    state: synaptix_llm_common::model::PrefillState,
    graph: std::sync::Arc<synaptix_core::device::cuda::CudaGraph>,
    stream: std::sync::Arc<synaptix_core::device::cuda::Stream>,
    hidden_size: usize,
}

impl HybridPipeline {
    fn verify_plain(
        &self,
        kv: &mut synaptix_llm_common::KvCache,
        toks: &[u32],
        device: Device,
    ) -> Result<VerifyStep, PipelineError> {
        use synaptix_core::grad::no_grad;
        use synaptix_core::tensor::Tensor;
        let n = toks.len();
        let chunk = Tensor::from_vec(toks.to_vec(), vec![1usize, n], device)
            .map_err(|e| PipelineError::Forward(e.to_string()))?;
        let hh = no_grad(|| self.model.forward_trunk(&chunk, kv))
            .map_err(|e| PipelineError::Forward(e.to_string()))?;
        let mut logits = Vec::with_capacity(n);
        let mut hidden = Vec::with_capacity(n);
        for i in 0..n {
            logits.push(self.model.head_at(&hh, i).map_err(|e| PipelineError::Forward(e.to_string()))?);
            hidden.push(hh.narrow(1, i, 1).map_err(|e| PipelineError::Forward(e.to_string()))?);
        }
        Ok(VerifyStep { logits, hidden })
    }
}

impl MtpGraph {
    fn run(
        &mut self,
        kv: &mut synaptix_llm_common::KvCache,
        toks: &[u32],
        pos: u32,
    ) -> Result<VerifyStep, PipelineError> {
        self.state
            .update(toks, pos)
            .map_err(|e| PipelineError::Forward(format!("mtp graph update: {e}")))?;
        self.graph
            .launch()
            .map_err(|e| PipelineError::Forward(format!("mtp graph launch: {e:?}")))?;
        self.stream
            .synchronize()
            .map_err(|e| PipelineError::Forward(format!("sync post-launch: {e:?}")))?;
        let n = toks.len();
        kv.seq_len = pos as usize + n;
        let row = |t: &synaptix_core::tensor::Tensor, i: usize| {
            t.narrow(0, i, 1)
                .and_then(|x| x.contiguous())
                .map_err(|e| PipelineError::Forward(format!("mtp graph row {i}: {e}")))
        };
        let mut logits = Vec::with_capacity(n);
        let mut hidden = Vec::with_capacity(n);
        for i in 0..n {
            logits.push(row(&self.state.logits, i)?);
            hidden.push(
                row(&self.state.hidden, i)?
                    .reshape(vec![1usize, 1, self.hidden_size])
                    .map_err(|e| PipelineError::Forward(format!("mtp graph hidden{i}: {e}")))?,
            );
        }
        Ok(VerifyStep { logits, hidden })
    }
}

#[derive(Debug, thiserror::Error)]
pub enum PipelineError {
    #[error("load: {0}")]
    Load(String),
    #[error("model: {0}")]
    Model(String),
    #[error("tokenize: {0}")]
    Tokenize(String),
    #[error("forward: {0}")]
    Forward(String),
}

impl From<ModelError> for PipelineError {
    fn from(e: ModelError) -> Self {
        Self::Model(e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn bundle_path() -> Option<PathBuf> {
        let p = PathBuf::from("models/qwen3.6 27B.syn");
        if p.exists() {
            Some(p)
        } else {
            None
        }
    }

    fn nvfp4_precision() -> PrecisionConfig {
        PrecisionConfig {
            compute: DType::BF16,
            attn_w: DType::NVFP4,
            mlp_w: DType::NVFP4,
            lm_head: DType::BF16,
            embed: DType::BF16,
            kv: DType::BF16,
        }
    }

    #[test]
    fn cuda_nvfp4_generates() {
        if std::env::var("SYN_QWEN_NEXT_CUDA").is_err() {
            return;
        }
        let Some(path) = bundle_path() else { return };
        synaptix_kernels_cpu::ensure_registered();
        synaptix_kernels_cuda::ensure_registered();
        let p = HybridPipeline::load_with_precision(&path, Device::Cuda(0), nvfp4_precision(), Some(2048))
            .expect("load nvfp4 cuda");
        let prompt = std::env::var("SYN_QWEN_NEXT_PROMPT").unwrap_or_else(|_| "The capital of France is".into());
        let ids = p.encode(&prompt).unwrap();
        let (new_ids, stats) = p
            .generate(
                &ids,
                GenerationConfig {
                    max_new_tokens: 32,
                    temperature: 0.0,
                    max_seq: Some(2048),
                    ..Default::default()
                },
            )
            .unwrap();
        let txt = p.decode(&new_ids).unwrap();
        eprintln!(
            "[qwen3-next cuda nvfp4] ids={new_ids:?}\n  '{txt}'\n  prefill_ms={} decode_ms={}",
            stats.prefill_ms, stats.decode_ms
        );
        assert!(!new_ids.is_empty());
    }

    fn nvfp4_f16_precision() -> PrecisionConfig {
        PrecisionConfig {
            compute: DType::F16,
            attn_w: DType::NVFP4,
            mlp_w: DType::NVFP4,
            lm_head: DType::F16,
            embed: DType::F16,
            kv: DType::F16,
        }
    }

    /// Сверка CUDA-graph decode против host-reference (та же модель, greedy):
    /// токены должны совпасть (с точностью до F16-compute). Также печатает
    /// tok/s обоих путей. Gated на `SYN_QWEN_NEXT_GRAPH` + наличие бандла.
    #[test]
    fn cuda_graph_matches_host() {
        if std::env::var("SYN_QWEN_NEXT_GRAPH").is_err() {
            return;
        }
        let Some(path) = bundle_path() else { return };
        synaptix_kernels_cpu::ensure_registered();
        synaptix_kernels_cuda::ensure_registered();
        let p = HybridPipeline::load_with_precision(&path, Device::Cuda(0), nvfp4_f16_precision(), Some(2048))
            .expect("load nvfp4 f16 cuda");
        let prompt = std::env::var("SYN_QWEN_NEXT_PROMPT").unwrap_or_else(|_| "The capital of France is".into());
        let ids = p.encode(&prompt).unwrap();
        let cfg = GenerationConfig {
            max_new_tokens: 96,
            temperature: 0.0,
            max_seq: Some(2048),
            ..Default::default()
        };

        let (host_ids, hstats) = p.generate(&ids, cfg.clone()).expect("host generate");
        let host_tps = host_ids.len() as f64 / (hstats.decode_ms.max(1) as f64 / 1000.0);
        let (graph_ids, gstats) = p.generate_with_graph(&ids, cfg).expect("graph generate");
        // decode_ms графа — чистый replay (capture не входит).
        let graph_tps = graph_ids.len() as f64 / (gstats.decode_ms.max(1) as f64 / 1000.0);

        eprintln!("[host ] decode_ms={} ({host_tps:.1} tok/s)\n  '{}'",
            hstats.decode_ms, p.decode(&host_ids).unwrap());
        eprintln!("[graph] decode_ms={} ({graph_tps:.1} tok/s replay)\n  '{}'",
            gstats.decode_ms, p.decode(&graph_ids).unwrap());

        // F16-graph vs F32-host greedy: префикс совпадает, дальше дрейфует
        // (как в qwen3-графе). Корректность = разумный префикс + связный вывод.
        let common = host_ids.iter().zip(&graph_ids).take_while(|(a, b)| a == b).count();
        eprintln!("[match] {common}/{} токенов префикса совпали; graph speedup ×{:.2}",
            host_ids.len(), graph_tps / host_tps.max(1e-6));
        assert!(!graph_ids.is_empty());
        assert!(common >= 8, "graph разошёлся слишком рано (токен {common}) — вероятен баг, не дрейф");
    }

    #[test]
    fn pipeline_generates_greedy() {
        if std::env::var("SYN_QWEN_NEXT_GENERATE").is_err() {
            return;
        }
        let Some(path) = bundle_path() else { return };
        synaptix_kernels_cpu::ensure_registered();
        let p = HybridPipeline::load(&path, Device::Cpu, DType::BF16).expect("load");
        let prompt = std::env::var("SYN_QWEN_NEXT_PROMPT").unwrap_or_else(|_| "The capital of France is".into());
        let ids = p.encode(&prompt).unwrap();
        let (new_ids, stats) = p
            .generate(
                &ids,
                GenerationConfig {
                    max_new_tokens: 16,
                    temperature: 0.0,
                    ..Default::default()
                },
            )
            .unwrap();
        let txt = p.decode(&new_ids).unwrap();
        eprintln!(
            "[qwen3-next cpu bf16] ids={new_ids:?}\n  '{txt}'\n  prefill_ms={} decode_ms={}",
            stats.prefill_ms, stats.decode_ms
        );
        assert!(!new_ids.is_empty());
    }
}
