//! Загрузка и генерация языковых моделей: детект архитектуры → нативный
//! pipeline (Qwen3 / Qwen3-Next-Hybrid / Llama / Gemma 3/4 / Muse-Glimmer) за
//! единым API; восстановление текстовой дельты из id-токенов (DeltaSink).
//! Добавление новой LLM-архитектуры = новая ветка в [`LlmPipeline`] /
//! [`load_llm`] — потребитель не меняется.

use super::*;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::Mutex;

use synaptix_core::dtype::DType;
use synaptix_core::precision::{parse_dtype, PrecisionConfig};
use synaptix_core::tensor::Tensor;
use synaptix_llm_common::{
    mrope, GenerationConfig, KvCache as LlmKvCache, LinearSnapshot, StreamSink,
};
use synaptix_llm_gemma3::pipeline::GemmaPipeline;
use synaptix_llm_gemma4::pipeline::{Gemma4Pipeline, MediaInput as Gemma4MediaInput};
use synaptix_llm_llama::pipeline::LlamaPipeline;
use synaptix_llm_lfm3::pipeline::Lfm3Pipeline;
use synaptix_llm_inkling2::{Inkling2Pipeline, Inkling2Session};
use synaptix_llm_gpt_oss::{GptOssPipeline, GptOssSession};
use synaptix_llm_mistral5::{Mistral5Pipeline, Mistral5Session};
use synaptix_llm_ling32::{Ling32MediaInput, Ling32Pipeline, Ling32Session};
use synaptix_llm_hy_v4_flash::{Hy4Pipeline, Hy4Session};
use synaptix_llm_muse_glimmer::pipeline::MusePipeline;
use synaptix_llm_muse_glimmer::DFlashCache;
use synaptix_llm_qwen3::pipeline::Qwen3Pipeline;
use synaptix_llm_qwen4_exp::pipeline::{
    MediaInput as Qwen4MediaInput, Qwen4ExpPipeline, Qwen4ExpSession,
};
use synaptix_llm_qwen3_next_hybrid::pipeline::{HybridPipeline, MediaInput};
use synaptix_tokenizer::ChatTemplate;

use super::super::arch::{config_max_seq, detect_llm_arch, LlmArch};

pub use synaptix_core::device::Device;
pub use synaptix_llm_common::GenerationConfig as RawGenerationConfig;
pub use synaptix_llm_common::model::lora::LoraInfo;


#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvDtypePolicy {
    F16,
    BF16,
    F32,
    MXFP8,
    NVFP4,
}

impl KvDtypePolicy {
    pub fn from_name(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "f16" | "fp16" | "half" => Some(Self::F16),
            "bf16" => Some(Self::BF16),
            "f32" | "fp32" => Some(Self::F32),
            "fp8e4m3" | "fp8_e4m3" | "fp8" | "mxfp8" => Some(Self::MXFP8),
            "nvfp4" | "fp4" => Some(Self::NVFP4),
            _ => None,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::BF16 => "bf16",
            Self::F32 => "f32",
            Self::MXFP8 => "fp8e4m3",
            Self::NVFP4 => "nvfp4",
        }
    }

    fn to_dtype(self) -> DType {
        match self {
            Self::F16 => DType::F16,
            Self::BF16 => DType::BF16,
            Self::F32 => DType::F32,
            Self::MXFP8 => DType::MXFP8,
            Self::NVFP4 => DType::NVFP4,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TiedEmbeddingsMode {
    Auto,
    Tied,
    Untied,
}

impl TiedEmbeddingsMode {
    pub fn from_name(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "tied" => Some(Self::Tied),
            "untied" => Some(Self::Untied),
            _ => None,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Tied => "tied",
            Self::Untied => "untied",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LayerSyncMode {
    #[default]
    Auto,
    Off,
    On,
}

impl FromStr for LayerSyncMode {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "off" => Ok(Self::Off),
            "on" => Ok(Self::On),
            other => Err(format!("неизвестный LayerSyncMode: {other}")),
        }
    }
}

#[derive(Debug, Clone)]
pub struct QuantPolicy {
    pub weights_storage: DType,
    /// Хранение весов ВНИМАНИЯ, если оно отличается от общего
    /// `weights_storage`. `None` — как у всех. У Gemma-4 квант проекций
    /// внимания заметен на глаз (греческий текст ломается на отдельных
    /// словах), а стоит он всего десятой доли скорости.
    pub attn_storage: Option<DType>,
    pub compute: DType,
    pub kv_dtype: KvDtypePolicy,
    pub lm_head_storage: DType,
    pub embed_storage: DType,
    pub tied_embeddings: TiedEmbeddingsMode,
    pub ssm_state_dtype: KvDtypePolicy,
    pub conv_state_dtype: KvDtypePolicy,
    pub preset_name: String,
    /// Перекодировать уже квантованный источник (NVFP4/MXFP8-бандл, блоки
    /// ggml из `.gguf`) в форматы политики при загрузке (двойной квант).
    /// Плотные источники квантуются в них и без этого флага. См.
    /// `synaptix_io::weights::transcode`.
    pub transcode: bool,
}

impl QuantPolicy {
    pub fn quality() -> Self {
        Self {
            weights_storage: DType::BF16,
            attn_storage: None,
            compute: DType::BF16,
            kv_dtype: KvDtypePolicy::BF16,
            lm_head_storage: DType::BF16,
            embed_storage: DType::BF16,
            tied_embeddings: TiedEmbeddingsMode::Auto,
            ssm_state_dtype: KvDtypePolicy::F32,
            conv_state_dtype: KvDtypePolicy::F16,
            preset_name: "quality".to_string(),
            transcode: false,
        }
    }

    pub fn balance() -> Self {
        Self {
            weights_storage: DType::NVFP4,
            attn_storage: None,
            compute: DType::F16,
            kv_dtype: KvDtypePolicy::F16,
            lm_head_storage: DType::MXFP8,
            embed_storage: DType::MXFP8,
            tied_embeddings: TiedEmbeddingsMode::Auto,
            ssm_state_dtype: KvDtypePolicy::F32,
            conv_state_dtype: KvDtypePolicy::F16,
            preset_name: "balance".to_string(),
            transcode: false,
        }
    }

    pub fn vram_saver() -> Self {
        Self {
            weights_storage: DType::NVFP4,
            attn_storage: None,
            compute: DType::F16,
            kv_dtype: KvDtypePolicy::F16,
            lm_head_storage: DType::NVFP4,
            embed_storage: DType::NVFP4,
            tied_embeddings: TiedEmbeddingsMode::Auto,
            ssm_state_dtype: KvDtypePolicy::F32,
            conv_state_dtype: KvDtypePolicy::F16,
            preset_name: "vram_saver".to_string(),
            transcode: false,
        }
    }

    /// Что во что перекодировать по этой политике: квантованные роли →
    /// их формат. Эмбеддинг перекодируется только в форматы, у которых есть
    /// gather (MXFP8, SQ); NVFP4-таблица читается ядром лишь после
    /// собственного кванта модели.
    pub fn transcode_spec(&self) -> synaptix_io::weights::transcode::TranscodeSpec {
        let q = |d: DType| d.is_quantized().then_some(d);
        let embed = match self.embed_storage {
            d @ (DType::MXFP8 | DType::Sq { .. }) => Some(d),
            _ => None,
        };
        synaptix_io::weights::transcode::TranscodeSpec {
            attn: self.attn_storage.and_then(q).or_else(|| q(self.weights_storage)),
            mlp: q(self.weights_storage),
            experts: q(self.weights_storage),
            lm_head: q(self.lm_head_storage),
            embed,
            requant: true,
            quantize_dense: false,
            include: Vec::new(),
            vision: None,
            rules: Vec::new(),
            components: Vec::new(),
            deltas: None,
            origin: None,
        }
    }

    pub fn detect_preset(&self) -> String {
        if self.preset_name.is_empty() {
            "custom".to_string()
        } else {
            self.preset_name.clone()
        }
    }

    pub fn to_precision(&self) -> Result<PrecisionConfig, LlmError> {
        let mut p = match self.weights_storage {
            DType::NVFP4 => PrecisionConfig::nvfp4(),
            DType::MXFP8 => PrecisionConfig::mxfp8(),
            DType::Sq { bits } => PrecisionConfig::sq(bits),
            _ => PrecisionConfig::dense(self.compute),
        };
        // Рабочий dtype — из политики: у квант-пресетов он по умолчанию F16,
        // а профилю Gemma-4 нужен BF16.
        p.compute = self.compute;
        p.kv = dense_kv(self.kv_dtype, self.compute).to_dtype();
        p.lm_head = self.lm_head_storage;
        p.embed = self.embed_storage;
        if let Some(a) = self.attn_storage {
            p.attn_w = a;
        }
        p.validate().map_err(LlmError::from)?;
        Ok(p)
    }
}

/// Настройки, при которых модель работает лучше всего. Считает их движок:
/// это он знает, какие пути у какой архитектуры выверены замерами, а
/// приложению остаётся их применить.
#[derive(Debug, Clone)]
pub struct OptimalProfile {
    pub policy: QuantPolicy,
    /// CUDA-graph на декоде.
    pub graph_decode: bool,
    /// Спекулятивный декод: MTP-голова у гибрида и Qwen4Exp, DFlash у
    /// Muse-Glimmer.
    pub speculation: bool,
    pub layer_sync: LayerSyncMode,
}

/// Выверенные настройки под архитектуру бандла.
///
/// KV-кэш у всех LLM держится в MXFP8: байт на элемент плюс E8M0-масштаб на
/// блок из 32 вместо двух байт — вдвое меньше VRAM на токен контекста. На
/// 24 ГБ это разница между полной резидентностью блоков и оффлоадом:
/// 07.09.2026 qwen3.8-27b с F16-кэшем (64 КБ/ток) на контексте 13k выселил
/// два блока из 64 и потерял 32 → 20 ток/с, хотя при 33 КБ/ток тот же ход
/// влезал с запасом в семь блоков. Послойно движок сам оставляет плотный
/// кэш там, где квантованный читать нечем (sliding-слои, head_dim не кратен
/// 32 — см. `DecoderModel::layer_kv_mxfp8`). CUDA-граф декода квантованный
/// кэш не выключает (`generate_graph_streaming_resume`).
///
/// У Qwen4Exp квантованный KV ещё и быстрее: ядро по таблице блоков читает
/// его напрямую, отчего QSA на длинном промпте почти на треть быстрее.
/// Спекуляция там выключена — шаг упирается в подкачку экспертов, и у
/// второго токена почти свой их набор, так что драфт только добавляет
/// работы. У Muse-Glimmer и гибрида наоборот: DFlash/MTP на greedy-пути
/// ничего не меняют в ответе и заметно ускоряют.
pub fn optimal_profile(path: &Path) -> OptimalProfile {
    let caps = super::super::device::cuda_caps(0).ok();
    optimal_profile_for(path, caps.as_deref())
}

pub fn optimal_profile_for_device(path: &Path, device: synaptix_core::device::Device) -> OptimalProfile {
    match device {
        synaptix_core::device::Device::Cuda(ord) => {
            let caps = super::super::device::cuda_caps(ord).ok();
            optimal_profile_for(path, caps.as_deref())
        }
        _ => cpu_profile(path),
    }
}

pub fn cpu_profile(path: &Path) -> OptimalProfile {
    use crate::facade::arch::LlmArch;
    let arch = crate::facade::arch::detect_llm_arch(path).ok();
    let mut policy = QuantPolicy::balance();
    policy.preset_name = "optimal".to_string();
    policy.weights_storage = DType::Sq { bits: 4 };
    policy.attn_storage = None;
    policy.lm_head_storage = DType::Sq { bits: 8 };
    policy.embed_storage = DType::F16;
    policy.compute = DType::F32;
    policy.kv_dtype = KvDtypePolicy::F16;
    policy.conv_state_dtype = KvDtypePolicy::F32;
    if matches!(arch, Some(LlmArch::Gemma4) | Some(LlmArch::Gemma3)) {
        policy.attn_storage = Some(DType::Sq { bits: 8 });
    }
    OptimalProfile { policy, graph_decode: false, speculation: false, layer_sync: LayerSyncMode::Auto }
}

/// Выверенные настройки под архитектуру бандла и возможности карты.
///
/// Без FP4-MMA (всё ниже Blackwell) NVFP4 в политике заменяется на SQ4:
/// плотный источник квантуется в переносимый формат тем же объёмом (4,625
/// против 4,25 бит на вес), а исполняется ядрами этапа 2 без деквантования
/// «на каждый вызов». Уже квантованный NVFP4-бандл остаётся как есть
/// (портируемый путь его читает), перекодировка — по флагу `transcode`.
/// MXFP8 у внимания Gemma не трогается: восемь бит там ради качества, а
/// без fp8-MMA он тоже исполним. `caps = None` (карты нет) — как на
/// Blackwell: политика описывает намерение, не устройство.
pub fn optimal_profile_for(path: &Path, caps: Option<&synaptix_kernels_cuda::caps::DeviceCaps>) -> OptimalProfile {
    let mut p = optimal_profile_blackwell(path);
    if let Some(c) = caps {
        if !c.fp4_mma() {
            let portable = |d: DType| if d == DType::NVFP4 { DType::Sq { bits: 4 } } else { d };
            p.policy.weights_storage = portable(p.policy.weights_storage);
            p.policy.attn_storage = p.policy.attn_storage.map(portable);
            p.policy.lm_head_storage = portable(p.policy.lm_head_storage);
            // NVFP4-таблицы эмбеддинга у не-Blackwell нет чем читать —
            // SQ4-таблица идёт тем же gather'ом, что и блоки GGUF.
            p.policy.embed_storage = portable(p.policy.embed_storage);
        }
    }
    p
}

fn optimal_profile_blackwell(path: &Path) -> OptimalProfile {
    use crate::facade::arch::LlmArch;
    let arch = crate::facade::arch::detect_llm_arch(path).ok();
    let mut policy = QuantPolicy::balance();
    policy.kv_dtype = KvDtypePolicy::MXFP8;
    policy.preset_name = "optimal".to_string();
    // Gemma-4: проекции внимания в MXFP8, а не NVFP4. Четырёх бит им не
    // хватает — у Gemma «тяжёлые» активации, и на NVFP4 в ответе
    // воспроизводимо ломаются отдельные слова («в уютном угpду»). Восемь бит
    // текст держат, а скорость почти та же: декод упирается в запуски ядер, а
    // не в чтение весов (85.1 против 81.2 ток/с на 5090 Laptop — разница в
    // пределах разброса, зато против плотного BF16 это +7 ток/с и −1.6 ГБ).
    if matches!(arch, Some(LlmArch::Gemma4)) {
        policy.attn_storage = Some(DType::MXFP8);
        // Слитый device-путь декода (09.09: 210 против ~105 ток/с) собран под
        // BF16-счёт — в нём Gemma и считается в HF; F16 на её тяжёлых
        // активациях терял младшие разряды. Эмбеддинги BF16: MXFP8-таблица
        // ходит своим ядром и закрывает захват графа. Голова NVFP4: текст
        // чист (см. docs/gemma4_2026.md), а MXFP8-голова стоила бы 0.4 мс на
        // токен из 4.75.
        policy.compute = DType::BF16;
        policy.embed_storage = DType::BF16;
        policy.lm_head_storage = DType::NVFP4;
    }
    // Gemma-3: те же «тяжёлые» активации, что у Gemma-4, — счёт в F16
    // переполняет residual (>65504), и модель выдаёт один и тот же токен
    // (11.09.2026: `ltx-gemma-3-12b-qat` на профиле balance отвечал
    // 262207×32). Счёт BF16, проекции внимания MXFP8, эмбеддинги и голова
    // (у Gemma-3 они связаны) BF16 — ровно тот набор, что сверен с
    // transformers в `ltx_gemma_hidden_states_match`.
    // KV плотный: с MXFP8-кэшем ответ Gemma-3 зависит от нарезки префилла
    // уже на втором токене (74 токена одним чанком и 26+48 расходятся), с
    // BF16 — только в хвосте, как у остальных архитектур. Sliding-слои
    // держат ring-окно, глобальных — каждый шестой, так что плотный кэш
    // стоит недорого.
    if matches!(arch, Some(LlmArch::Gemma3)) {
        policy.attn_storage = Some(DType::MXFP8);
        policy.compute = DType::BF16;
        policy.embed_storage = DType::BF16;
        policy.lm_head_storage = DType::BF16;
        policy.kv_dtype = KvDtypePolicy::BF16;
    }
    // Audio Flamingo Next (языковая часть — Qwen2.5-7B): у Qwen2.5 крупные
    // выбросы активаций, и на F16-счёте с MXFP8-эмбеддингами ответ о звуке
    // переворачивался (24.11: бас-дроп — «high-pitched beep» вместо «low,
    // sustained bass note» у эталона). Счёт и эмбеддинги BF16 — ответ
    // совпадает с BF16-эталоном.
    // KV плотный: у Qwen2 в K крупные выбросы (смещения `k_proj`), и
    // MXFP8-кэш их съедает — именно он и переворачивал ответ.
    if crate::facade::arch::model_type(path).as_deref() == Some("musicflamingo") {
        policy.compute = DType::BF16;
        policy.embed_storage = DType::BF16;
        policy.kv_dtype = KvDtypePolicy::BF16;
    }
    // Маленькие модели (плотный .syn до 4 ГиБ — до ~2B параметров в bf16):
    // квант на загрузке им вреден, а экономить нечего. NVFP4 ломает речь 1B
    // (MiniCPM-V 4.7 1B: «искусственный интелм из машиней»), MXFP8 подмешивает
    // ошибки в факты; плотные веса в compute-типе дают ответ bf16-эталона при
    // той же скорости графового декода (F16: 203 против 210 ток/с у MXFP8).
    // Квантованные бандлы и GGUF-блоки идут как есть — правило только для
    // плотных источников.
    if dense_small_model(path) {
        let d = policy.compute;
        policy.weights_storage = d;
        policy.attn_storage = None;
        policy.lm_head_storage = d;
        policy.embed_storage = d;
        policy.kv_dtype = if d == DType::BF16 { KvDtypePolicy::BF16 } else { KvDtypePolicy::F16 };
    }
    if crate::facade::arch::bundle_has_quant_globals(path) {
        policy.compute = DType::BF16;
    }
    if matches!(arch, Some(LlmArch::MuseGlimmer)) && crate::facade::arch::bundle_has_quant_globals(path) {
        policy.kv_dtype = KvDtypePolicy::NVFP4;
    }
    policy.kv_dtype = dense_kv(policy.kv_dtype, policy.compute);
    let speculation = matches!(arch, Some(LlmArch::MuseGlimmer) | Some(LlmArch::Hybrid));
    // Графовый декод: шаг захватывается целиком, квантованный KV, MXFP8-голова
    // и -эмбеддинги ему не мешают (позиция и токен шага в device-буферах).
    // Замеры 26.09.2026 на 5090 Laptop, MXFP8-KV: Gemma-4 +83 % (108 → 199
    // ток/с), Qwen3-0.6B +4…7 %, Gemma-3-1B +5 %, Llama-3.2-1B +1 %,
    // Muse-Glimmer 0 %. Но граф захватывается заново на каждом ходу (Gemma-4
    // ~360 мс, Qwen3-0.6B ~100 мс), поэтому по умолчанию он там, где выигрыш
    // это окупает; Llama/Muse — по тумблеру в настройках модели. Гибриду
    // обычный граф вреден (−3…5 %: его linear-ядра на device-пути медленнее)
    // — у него свой MTP-граф, от этого флага не зависящий (+11 % на greedy).
    // Пайплайн сам откажется там, где граф невозможен (частичный оффлоад, MoE
    // без device-пути).
    // MoE-гибрид (Qwen3.5-MoE, MiniCPM-V 4.7 35B): шаг декода латентный —
    // 3B активных весов и сотни мелких ядер; слитый device-путь блока под
    // графом даёт 103 → 120 ток/с (15.10.2026). Плотным гибридам граф по-
    // прежнему не нужен: они упираются в чтение весов (27B: 30.6 против 30.0).
    let moe_hybrid = matches!(arch, Some(LlmArch::Hybrid)) && crate::facade::arch::has_moe_experts(path);
    let ptq_hybrid = matches!(arch, Some(LlmArch::Hybrid))
        && crate::facade::arch::bundle_quant_formats(path).iter().any(|(f, _)| f == "ggml:ptq1_0");
    let graph_decode = matches!(
        arch,
        Some(LlmArch::Gemma4) | Some(LlmArch::Qwen3) | Some(LlmArch::Gemma3) | Some(LlmArch::MuseGlimmer)
    ) || moe_hybrid
        || ptq_hybrid;
    OptimalProfile {
        policy,
        graph_decode,
        speculation,
        layer_sync: LayerSyncMode::Auto,
    }
}

/// KV-кэш в MXFP8 принудительно выключен (04.12.2026, решение владельца):
/// проверяется гипотеза, что потери качества у всех моделей шли от
/// квантованного KV, а не от весов. Любой запрос MXFP8 — профиль, настройки
/// службы, `--kv-dtype fp8` — даёт плотный KV в типе счёта модели.
pub const KV_MXFP8_DISABLED: bool = true;

fn dense_kv(kv: KvDtypePolicy, compute: DType) -> KvDtypePolicy {
    match kv {
        KvDtypePolicy::MXFP8 if KV_MXFP8_DISABLED => {
            if compute == DType::BF16 { KvDtypePolicy::BF16 } else { KvDtypePolicy::F16 }
        }
        k => k,
    }
}

/// Плотный `.syn` меньше 4 ГиБ (см. `optimal_profile_blackwell`): веса такой
/// модели на загрузке не квантуются.
fn dense_small_model(path: &Path) -> bool {
    const LIMIT: u64 = 4 << 30;
    path.extension().is_some_and(|e| e == "syn")
        && std::fs::metadata(path).is_ok_and(|m| m.len() < LIMIT)
        && crate::facade::arch::bundle_quant_formats(path).is_empty()
}

/// `--kv-dtype` → DType KV-кеша. `fp8`/`mxfp8` → MXFP8 (Blackwell block-scale);
/// иначе compute dtype.
pub fn parse_kv_dtype(s: Option<&str>, compute: DType) -> DType {
    s.and_then(KvDtypePolicy::from_name).map(KvDtypePolicy::to_dtype).unwrap_or(compute)
}

/// Строит [`PrecisionConfig`] из CLI-стиля: пресет (`quant`) → override compute →
/// override весов (storage/lm-head/embed) → kv. Override приоритетнее пресета.
/// Дефолт = dense BF16 (none-пресет без compute_dtype). Общий для CLI и synthos.
pub fn build_precision(
    quant: Option<&str>,
    compute_dtype: Option<&str>,
    storage_dtype: Option<&str>,
    lm_head_dtype: Option<&str>,
    embed_dtype: Option<&str>,
    kv_dtype: Option<&str>,
) -> Result<PrecisionConfig, String> {
    let quant = quant.unwrap_or("none").to_ascii_lowercase();
    let preset = PrecisionConfig::from_preset(&quant)
        .ok_or_else(|| format!("unknown quant '{quant}' (none|nvfp4|fp8|mxfp8|sq1…sq8)"))?;

    let compute = match compute_dtype {
        Some(s) => parse_dtype(s).ok_or_else(|| format!("bad compute-dtype '{s}'"))?,
        None if quant == "none" => DType::BF16,
        None => preset.compute,
    };

    let mut p = if quant == "none" {
        PrecisionConfig::dense(compute)
    } else {
        PrecisionConfig { compute, ..preset }
    };

    if let Some(s) = storage_dtype {
        let dt = parse_dtype(s).ok_or_else(|| format!("bad storage-dtype '{s}'"))?;
        p.attn_w = dt;
        p.mlp_w = dt;
    }
    if let Some(s) = lm_head_dtype {
        p.lm_head = parse_dtype(s).ok_or_else(|| format!("bad lm-head-dtype '{s}'"))?;
    }
    if let Some(s) = embed_dtype {
        p.embed = parse_dtype(s).ok_or_else(|| format!("bad embed-dtype '{s}'"))?;
    }
    p.kv = parse_kv_dtype(kv_dtype, p.compute);
    p.validate()?;
    Ok(p)
}


pub struct LlmConfig {
    pub max_seq_len: usize,
}

// ── Нативный pipeline (Qwen3 / Hybrid / Llama / Gemma3) ──────────────────────

enum LlmPipeline {
    Qwen3(Qwen3Pipeline),
    Qwen4Exp(Qwen4ExpPipeline),
    /// Inkling-2: зацикленный трансформер со своим кэшем (KV всех слотов
    /// цикла и состояния коротких свёрток), без общего `DecoderModel`.
    Inkling2(Inkling2Pipeline),
    /// Hy4-flash (tencent): MLA по латентному кэшу, iHC, латентный MoE, engram — свой кэш и сессия.
    Hy4(Hy4Pipeline),
    /// GPT-OSS (OpenAI): GQA с синками и SWA/Full, YaRN RoPE, MoE 128/4 MXFP4 zero-copy.
    GptOss(GptOssPipeline),
    /// Ling-3.2-Air (inclusionAI): гибрид KDA + Absorbed MLA + MoE 512/8 NVFP4 zero-copy.
    Ling32(Ling32Pipeline),
    /// Mistral 5 (Nano): GDP + MQA без RoPE, широкий остаток, латентный MoE MXFP4 zero-copy.
    Mistral5(Mistral5Pipeline),
    Hybrid(HybridPipeline),
    Llama(LlamaPipeline),
    Lfm3(Lfm3Pipeline),
    Gemma3(GemmaPipeline),
    Gemma4(Gemma4Pipeline),
    MuseGlimmer(MusePipeline),
}

impl LlmPipeline {
    /// Общий декодер модели — у архитектур на `DecoderModel`.
    fn decoder_mut(&mut self) -> Option<&mut synaptix_llm_common::DecoderModel> {
        match self {
            Self::Qwen3(p) => Some(&mut p.model),
            Self::Hybrid(p) => Some(&mut p.model),
            Self::Llama(p) => Some(&mut p.model),
            Self::Lfm3(p) => Some(&mut p.model),
            Self::Gemma3(p) => Some(&mut p.model),
            Self::Gemma4(p) => Some(&mut p.model),
            Self::MuseGlimmer(p) => Some(&mut p.model),
            Self::Qwen4Exp(_) | Self::Inkling2(_) | Self::Hy4(_) | Self::GptOss(_) | Self::Ling32(_) | Self::Mistral5(_) => None,
        }
    }

    fn decoder(&self) -> Option<&synaptix_llm_common::DecoderModel> {
        match self {
            Self::Qwen3(p) => Some(&p.model),
            Self::Hybrid(p) => Some(&p.model),
            Self::Llama(p) => Some(&p.model),
            Self::Lfm3(p) => Some(&p.model),
            Self::Gemma3(p) => Some(&p.model),
            Self::Gemma4(p) => Some(&p.model),
            Self::MuseGlimmer(p) => Some(&p.model),
            Self::Qwen4Exp(_) | Self::Inkling2(_) | Self::Hy4(_) | Self::GptOss(_) | Self::Ling32(_) | Self::Mistral5(_) => None,
        }
    }

    fn rope_capacity(&self) -> usize {
        match self {
            Self::Qwen3(p) => p.model.rope_capacity(),
            Self::Qwen4Exp(p) => p.rope_capacity(),
            // Позиции — относительный bias, RoPE нет: потолок — контекст модели.
            Self::Inkling2(p) => p.config.text.model_max_length.unwrap_or(1 << 20),
            Self::Hy4(p) => p.config.max_position_embeddings,
            Self::GptOss(p) => p.config.max_position_embeddings,
            // RoPE нет: потолок — контекст модели.
            Self::Mistral5(p) => p.config.max_positions,
            Self::Ling32(p) => p.config().text.max_position_embeddings,
            Self::Hybrid(p) => p.model.rope_capacity(),
            Self::Llama(p) => p.model.rope_capacity(),
            Self::Lfm3(p) => p.model.rope_capacity(),
            Self::Gemma3(p) => p.model.rope_capacity(),
            Self::Gemma4(p) => p.model.rope_capacity(),
            Self::MuseGlimmer(p) => p.model.rope_capacity(),
        }
    }

    fn release_device_caches(&self) {
        match self {
            Self::Qwen4Exp(p) => p.release_device_caches(),
            Self::Hy4(p) => p.release_device_caches(),
            Self::GptOss(p) => p.model.drop_zc_layers(),
            Self::Mistral5(p) => p.release_device_caches(),
            _ => {}
        }
    }

    fn kv_bytes_per_token(&self) -> usize {
        match self {
            Self::Qwen3(p) => p.model.kv_bytes_per_token(),
            Self::Qwen4Exp(p) => p.kv_bytes_per_token(),
            // Ставка новой сессии (BF16); память под неё пайплайн освобождает
            // сам — переводом экспертов в zero-copy, затем KV в MXFP8.
            Self::Inkling2(p) => p.kv_bytes_per_token(),
            Self::Hy4(p) => p.kv_bytes_per_token(),
            Self::GptOss(p) => p.kv_bytes_per_token(),
            Self::Mistral5(p) => p.kv_bytes_per_token(),
            Self::Ling32(p) => p.kv_bytes_per_token(),
            // Кэш MTP-головы растёт вместе с контекстом (у Qwen3.8-27B — плотный
            // слой, 4 КБ на токен: на 262К это гигабайт, которого плану
            // не хватало — сессия падала по памяти при создании).
            Self::Hybrid(p) => {
                p.model.kv_bytes_per_token()
                    + if mtp_enabled() { p.mtp.as_ref().map(|m| m.kv_bytes_per_token()).unwrap_or(0) } else { 0 }
            }
            Self::Llama(p) => p.model.kv_bytes_per_token(),
            Self::Lfm3(p) => p.model.kv_bytes_per_token(),
            Self::Gemma3(p) => p.model.kv_bytes_per_token(),
            Self::Gemma4(p) => p.model.kv_bytes_per_token(),
            Self::MuseGlimmer(p) => p.model.kv_bytes_per_token(),
        }
    }

    /// Вес одного блока и их число — единицы планирования частичного
    /// оффлоада. `None` — архитектура его не поддерживает (MoE со своим
    /// кэшем экспертов и т.п.).
    fn block_offload_shape(&self) -> Option<(usize, usize)> {
        match self {
            Self::Qwen3(p) => Some((p.model.block_bytes(), p.model.block_count())),
            Self::Hybrid(p) => Some((p.model.block_bytes(), p.model.block_count())),
            Self::Llama(p) => Some((p.model.block_bytes(), p.model.block_count())),
            Self::Lfm3(p) => Some((p.model.block_bytes(), p.model.block_count())),
            Self::Gemma3(p) => Some((p.model.block_bytes(), p.model.block_count())),
            // Ветка MoE блок целиком на хост не переносит — оффлоада блоков нет.
            Self::Gemma4(_) => None,
            Self::MuseGlimmer(p) => Some((p.model.block_bytes(), p.model.block_count())),
            // У Qwen4Exp свой оффлоад — кэш экспертов; у Inkling-2 — свой режим
            // памяти по длине сессии (эксперты zero-copy, KV MXFP8).
            Self::Qwen4Exp(_) | Self::Inkling2(_) | Self::Hy4(_) | Self::GptOss(_) | Self::Ling32(_) | Self::Mistral5(_) => None,
        }
    }

    /// Пик активаций префилла `tokens` новых токенов и кусок, которым он
    /// идёт; (0, 0) — архитектура оценки не даёт (хватает общего запаса).
    fn prefill_act_bytes(&self, tokens: usize) -> (usize, usize) {
        match self {
            Self::Hybrid(p) => p.prefill_act_bytes(tokens, prefill_chunk_size()),
            _ => (0, 0),
        }
    }

    fn block_bytes_max(&self) -> usize {
        match self {
            Self::Qwen3(p) => p.model.block_bytes_max(),
            Self::Hybrid(p) => p.model.block_bytes_max(),
            Self::Llama(p) => p.model.block_bytes_max(),
            Self::Lfm3(p) => p.model.block_bytes_max(),
            Self::Gemma3(p) => p.model.block_bytes_max(),
            Self::MuseGlimmer(p) => p.model.block_bytes_max(),
            Self::Gemma4(_) | Self::Qwen4Exp(_) | Self::Inkling2(_) | Self::Hy4(_) | Self::GptOss(_) | Self::Ling32(_) | Self::Mistral5(_) => 0,
        }
    }

    fn resident_blocks(&self) -> Option<usize> {
        match self {
            Self::Qwen3(p) => Some(p.model.resident_blocks()),
            Self::Hybrid(p) => Some(p.model.resident_blocks()),
            Self::Llama(p) => Some(p.model.resident_blocks()),
            Self::Lfm3(p) => Some(p.model.resident_blocks()),
            Self::Gemma3(p) => Some(p.model.resident_blocks()),
            Self::Gemma4(_) => None,
            Self::MuseGlimmer(p) => Some(p.model.resident_blocks()),
            Self::Qwen4Exp(_) | Self::Inkling2(_) | Self::Hy4(_) | Self::GptOss(_) | Self::Ling32(_) | Self::Mistral5(_) => None,
        }
    }

    /// Эксперты MoE — с карты в RAM (см. `DecoderModel::offload_experts`).
    fn offload_experts(&mut self, path: &Path) -> Result<bool, LlmError> {
        match self {
            Self::Hybrid(p) => p.offload_experts(path).map_err(|e| LlmError(e.to_string())),
            Self::Gemma4(p) => p.offload_experts().map_err(|e| LlmError(e.to_string())),
            _ => Ok(false),
        }
    }

    /// Таблица эмбеддингов — в закреплённую RAM (см. `DecoderModel::map_embeddings`).
    fn map_embeddings(&mut self) -> bool {
        match self {
            Self::Qwen3(p) => p.model.map_embeddings(),
            Self::Hybrid(p) => p.model.map_embeddings(),
            Self::Llama(p) => p.model.map_embeddings(),
            Self::Lfm3(p) => p.model.map_embeddings(),
            Self::Gemma3(p) => p.model.map_embeddings(),
            Self::MuseGlimmer(p) => p.model.map_embeddings(),
            Self::Gemma4(_) | Self::Qwen4Exp(_) | Self::Inkling2(_) | Self::Hy4(_) | Self::GptOss(_) | Self::Ling32(_) | Self::Mistral5(_) => false,
        }
    }

    fn set_block_residency(&mut self, resident: usize) -> Option<usize> {
        match self {
            Self::Qwen3(p) => Some(p.model.set_block_residency(resident)),
            Self::Hybrid(p) => Some(p.model.set_block_residency(resident)),
            Self::Llama(p) => Some(p.model.set_block_residency(resident)),
            Self::Lfm3(p) => Some(p.model.set_block_residency(resident)),
            Self::Gemma3(p) => Some(p.model.set_block_residency(resident)),
            Self::Gemma4(_) => None,
            Self::MuseGlimmer(p) => Some(p.model.set_block_residency(resident)),
            Self::Qwen4Exp(_) | Self::Inkling2(_) | Self::Hy4(_) | Self::GptOss(_) | Self::Ling32(_) | Self::Mistral5(_) => None,
        }
    }

    fn kv_fixed_bytes(&self, batch: usize, max_seq: usize) -> usize {
        match self {
            Self::Qwen3(p) => p.model.kv_fixed_bytes(batch, max_seq),
            Self::Qwen4Exp(p) => p.kv_fixed_bytes(batch, max_seq),
            // Кольца SWA-слотов (окно + чанк префилла) и состояния свёрток.
            Self::Inkling2(p) => p.kv_fixed_bytes(),
            Self::Hy4(_) | Self::GptOss(_) | Self::Ling32(_) | Self::Mistral5(_) => 0,
            Self::Hybrid(p) => p.model.kv_fixed_bytes(batch, max_seq),
            Self::Llama(p) => p.model.kv_fixed_bytes(batch, max_seq),
            Self::Lfm3(p) => p.model.kv_fixed_bytes(batch, max_seq),
            Self::Gemma3(p) => p.model.kv_fixed_bytes(batch, max_seq),
            Self::Gemma4(p) => p.model.kv_fixed_bytes(batch, max_seq),
            Self::MuseGlimmer(p) => p.model.kv_fixed_bytes(batch, max_seq),
        }
    }

    /// Генерация по промпту с медиа-вложениями (см. `LlmRunner::generate_streaming_media`).
    ///
    /// Обе мультимодальные архитектуры (Muse Glimmer, Qwen-гибрид) берут
    /// эмбеддинги склеенными по модальности в порядке появления в промпте
    /// и разбирают их курсорами по прогонам своих токенов-заполнителей.
    fn generate_streaming_media(
        &self,
        prompt_ids: &[u32],
        media: &[&MediaEmbedding],
        cfg: GenerationConfig,
        sink: &mut dyn StreamSink,
    ) -> Result<(), LlmError> {
        match self {
            LlmPipeline::MuseGlimmer(p) => {
                let pairs = muse_media_inputs(p, media)?;
                let refs: Vec<(u32, &Tensor)> = pairs.iter().map(|(pad, t)| (*pad, t)).collect();
                p.generate_with_media_pairs(prompt_ids, &refs, cfg, sink)
                    .map(|_| ())
                    .map_err(|e| LlmError(e.to_string()))
            }
            LlmPipeline::Hybrid(p) => {
                let inputs = hybrid_media_inputs(p, media)?;
                p.generate_with_media(prompt_ids, &inputs, cfg, sink)
                    .map(|_| ())
                    .map_err(|e| LlmError(e.to_string()))
            }
            // Та же разметка, что у гибрида, только сетка блока трёхмерна:
            // блок картинки и блок группы кадров — это `t = 1`, ось времени
            // ведёт таймкод в тексте (см. `VideoPromptInfo::prompt_block`).
            LlmPipeline::Qwen4Exp(p) => {
                let inputs = qwen4_media_inputs(p, media)?;
                p.generate_media_streaming(prompt_ids, &inputs, cfg, sink)
                    .map(|_| ())
                    .map_err(|e| LlmError(e.to_string()))
            }
            LlmPipeline::Gemma4(p) => {
                let inputs = gemma4_media_inputs(p, media)?;
                p.generate_media_streaming(prompt_ids, &inputs, cfg, sink)
                    .map(|_| ())
                    .map_err(|e| LlmError(e.to_string()))
            }
            // Только картинки: по плейсхолдеру на каждую, признаки — в том же порядке.
            LlmPipeline::Inkling2(p) => {
                if media.iter().any(|m| m.kind != MediaKind::Image) {
                    return Err(LlmError("Inkling-2 принимает только картинки".into()));
                }
                let embeds: Vec<&Tensor> = media.iter().map(|m| &m.embeds).collect();
                p.generate_media_streaming(prompt_ids, &embeds, &cfg, sink)
                    .map(|_| ())
                    .map_err(|e| LlmError(e.to_string()))
            }
            // Hy4: разовая сессия, картинки с сетками (позиции M-RoPE).
            LlmPipeline::Hy4(p) => {
                if media.iter().any(|m| m.kind != MediaKind::Image) {
                    return Err(LlmError("Hy4-flash принимает только картинки".into()));
                }
                let images: Vec<(&Tensor, u64, (usize, usize))> = media.iter().enumerate().map(|(i, m)| (&m.embeds, i as u64, m.grid_hw)).collect();
                let ctx = cfg.max_seq.unwrap_or(prompt_ids.len() + cfg.max_new_tokens + 1).min(prompt_ids.len() + cfg.max_new_tokens + 1);
                let mut s = p.new_session(ctx).map_err(|e| LlmError(e.to_string()))?;
                p.generate_cached_media_streaming(&mut s, prompt_ids, &images, &cfg, sink)
                    .map(|_| ())
                    .map_err(|e| LlmError(e.to_string()))
            }
            LlmPipeline::Mistral5(p) => {
                if media.iter().any(|m| m.kind != MediaKind::Image) {
                    return Err(LlmError("Mistral 5 принимает только картинки".into()));
                }
                let images: Vec<(&Tensor, u64)> = media.iter().enumerate().map(|(i, m)| (&m.embeds, i as u64)).collect();
                let mut s = p.new_session(prompt_ids.len() + cfg.max_new_tokens + 1).map_err(|e| LlmError(e.to_string()))?;
                p.generate_cached_media_streaming(&mut s, prompt_ids, &images, &cfg, sink)
                    .map(|_| ())
                    .map_err(|e| LlmError(e.to_string()))
            }
            LlmPipeline::Ling32(p) => {
                let inputs = ling32_media_inputs(p, media)?;
                p.generate_media_streaming(prompt_ids, &inputs, &cfg, sink)
                    .map(|_| ())
                    .map_err(|e| LlmError(e.to_string()))
            }
            _ => Err(LlmError("архитектура не принимает медиа-вход".into())),
        }
    }

    /// Блок-заполнитель картинки в тексте промпта. Спецтокены у архитектур
    /// свои: Muse Glimmer — `<|image_start|><|patch|>…<|image_end|>`,
    /// Qwen-гибрид, Qwen4Exp и Ling32 — `<|vision_start|><|image_pad|>…<|vision_end|>`.
    fn image_block(&self, tokens: usize) -> String {
        match self {
            LlmPipeline::Hybrid(_) | LlmPipeline::Qwen4Exp(_) | LlmPipeline::Ling32(_) => format!(
                "{QWEN_VISION_START_TOKEN}{}{QWEN_VISION_END_TOKEN}",
                QWEN_IMAGE_PAD_TOKEN.repeat(tokens)
            ),
            // Gemma-4: `<|image>` … `<image|>` вокруг прогона мягких токенов.
            LlmPipeline::Gemma4(_) => format!(
                "{GEMMA4_IMAGE_START_TOKEN}{}{GEMMA4_IMAGE_END_TOKEN}",
                GEMMA4_IMAGE_PAD_TOKEN.repeat(tokens)
            ),
            // Inkling-2: один плейсхолдер на картинку; пайплайн сам выносит его
            // в часть `<|content_image|>` и разворачивает в `tokens` строк.
            LlmPipeline::Inkling2(_) => synaptix_llm_inkling2::vision::IMAGE_TOKEN.to_string(),
            LlmPipeline::Hy4(p) => p.image_block(tokens),
            _ => format!(
                "{IMAGE_START_TOKEN}{}{IMAGE_END_TOKEN}",
                IMAGE_PAD_TOKEN.repeat(tokens)
            ),
        }
    }

    fn generate_streaming(
        &self,
        prompt_ids: &[u32],
        cfg: GenerationConfig,
        sink: &mut dyn StreamSink,
    ) -> Result<(), LlmError> {
        match self {
            LlmPipeline::Qwen3(p) => {
                if graph_decode_enabled() && p.graph_decode_supported() {
                    return p
                        .generate_with_graph_streaming(prompt_ids, cfg, sink)
                        .map(|_| ())
                        .map_err(|e| LlmError(e.to_string()));
                }
                p.generate_streaming(prompt_ids, cfg, sink)
                    .map(|_| ())
                    .map_err(|e| LlmError(e.to_string()))
            }
            LlmPipeline::Qwen4Exp(p) => p
                .generate_streaming(prompt_ids, cfg, sink)
                .map(|_| ())
                .map_err(|e| LlmError(e.to_string())),
            LlmPipeline::Inkling2(p) => p
                .generate_streaming(prompt_ids, &cfg, sink)
                .map(|_| ())
                .map_err(|e| LlmError(e.to_string())),
            LlmPipeline::Hy4(p) => p
                .generate_streaming(prompt_ids, &cfg, sink)
                .map(|_| ())
                .map_err(|e| LlmError(e.to_string())),
            LlmPipeline::GptOss(p) => p
                .generate_streaming(prompt_ids, &cfg, sink)
                .map(|_| ())
                .map_err(|e| LlmError(e.to_string())),
            LlmPipeline::Mistral5(p) => p
                .generate_streaming(prompt_ids, &cfg, sink)
                .map(|_| ())
                .map_err(|e| LlmError(e.to_string())),
            LlmPipeline::Ling32(p) => p
                .generate_streaming(prompt_ids, &cfg, sink)
                .map(|_| ())
                .map_err(|e| LlmError(e.to_string())),
            LlmPipeline::MuseGlimmer(p) => {
                if cfg.constraint.is_none() && dflash_enabled() && p.has_dflash() {
                    return p
                        .generate_dflash_streaming(prompt_ids, cfg, sink)
                        .map(|_| ())
                        .map_err(|e| LlmError(e.to_string()));
                }
                if cfg.temperature == 0.0 && matches!(p.model.device, Device::Cuda(_)) {
                    return p
                        .generate_lookup_streaming(prompt_ids, cfg, sink)
                        .map(|_| ())
                        .map_err(|e| LlmError(e.to_string()));
                }
                if graph_decode_enabled() && p.graph_decode_supported() {
                    return p
                        .generate_with_graph_streaming(prompt_ids, cfg, sink)
                        .map(|_| ())
                        .map_err(|e| LlmError(e.to_string()));
                }
                p.generate_streaming(prompt_ids, cfg, sink)
                    .map(|_| ())
                    .map_err(|e| LlmError(e.to_string()))
            }
            LlmPipeline::Hybrid(p) => {
                if cfg.constraint.is_none() && mtp_enabled() && p.has_mtp() {
                    {
                        return p
                            .generate_mtp_with_graph(prompt_ids, cfg, sink)
                            .map(|_| ())
                            .map_err(|e| LlmError(e.to_string()));
                    }
                }
                if graph_decode_enabled() && p.graph_decode_supported() {
                    return p
                        .generate_with_graph_streaming(prompt_ids, cfg, sink)
                        .map(|_| ())
                        .map_err(|e| LlmError(e.to_string()));
                }
                p.generate_streaming(prompt_ids, cfg, sink)
                    .map(|_| ())
                    .map_err(|e| LlmError(e.to_string()))
            }
            // Llama/Gemma-3 — нативный стрим общего декодера с полным
            // сэмплером (до 11.09.2026 гоняли eager `generate` и прокручивали
            // id через sink, без top_k/top_p/штрафов). Тем же путём идёт и
            // ход с префикс-KV — чтобы ход с кэшем и без совпадали.
            LlmPipeline::Llama(p) => {
                if graph_decode_enabled() && p.graph_decode_supported() {
                    return p
                        .generate_with_graph_streaming(prompt_ids, cfg, sink)
                        .map(|_| ())
                        .map_err(|e| LlmError(e.to_string()));
                }
                p.generate_streaming(prompt_ids, cfg, sink)
                    .map(|_| ())
                    .map_err(|e| LlmError(e.to_string()))
            }
            LlmPipeline::Lfm3(p) => p
                .generate_streaming(prompt_ids, cfg, sink)
                .map(|_| ())
                .map_err(|e| LlmError(e.to_string())),
            // У Gemma-4 стрим нативный: общий декодер умеет token-by-token.
            // Шаг декода захватывается CUDA-графом, когда профиль позволяет:
            // MoE считается целиком на карте, поэтому выгрузок внутри шага нет.
            LlmPipeline::Gemma4(p) => {
                if graph_decode_enabled() && p.graph_decode_supported() {
                    return p
                        .generate_with_graph_streaming(prompt_ids, cfg, sink)
                        .map(|_| ())
                        .map_err(|e| LlmError(e.to_string()));
                }
                p.generate_streaming(prompt_ids, cfg, sink)
                    .map(|_| ())
                    .map_err(|e| LlmError(e.to_string()))
            }
            LlmPipeline::Gemma3(p) => {
                if graph_decode_enabled() && p.graph_decode_supported() {
                    return p
                        .generate_with_graph_streaming(prompt_ids, cfg, sink)
                        .map(|_| ())
                        .map_err(|e| LlmError(e.to_string()));
                }
                p.generate_streaming(prompt_ids, cfg, sink)
                    .map(|_| ())
                    .map_err(|e| LlmError(e.to_string()))
            }
        }
    }
}

/// Персистентный KV-кэш диалога («префикс-KV»).
///
/// Держит посчитанный префикс и токены, которым он соответствует, поэтому ход
/// дописывает в кэш только НОВЫЙ хвост промпта, а не считает историю заново.
///
/// Точка возврата ставится на КОНЕЦ ПРОМПТА, а не на конец хода: chat-шаблон
/// перерисовывает реплику ассистента (у Qwen3 — `<think>` из промпта плюс
/// сгенерённый текст → `<think>\n\n</think>\n\n` + текст), так что
/// сгенерированные токены новому промпту префиксом не являются, а весь промпт
/// прошлого хода — является.
pub struct LlmKvSession {
    kv: LlmKvCache,
    ids: Vec<u32>,
    ctx_tokens: usize,
    kind: SessionKind,
    /// Медиа, вошедшие в кэшированный префикс (`ids`). Токены заполнителей у
    /// двух разных картинок одинаковы, так что промпт с той же разметкой, но
    /// другим вложением на её месте префиксом считаться не должен. У
    /// Qwen4Exp то же ведёт сама [`Qwen4ExpSession`].
    media: Vec<MediaSig>,
    /// Граница точки возврата следующего хода (см. [`Self::set_resume_at`]).
    resume_at: Option<usize>,
    /// Поколение набора адаптеров LoRA, при котором считался кэш.
    lora_gen: u64,
}

/// Голова сессии префикс-KV на хосте: токены точки возврата и состояние
/// кэша на ней, без привязки к устройству и ёмкости. Её можно записать на
/// диск ([`Self::to_bytes`]) и поднять в новую сессию ([`Llm::import_kv_head`]):
/// так служба держит головы ролей дольше, чем позволяет RAM, и даёт разным
/// ролям одну общую голову проекта. Пока умеет Qwen4Exp (Qwen3.8-Flash-Next).
#[derive(Clone)]
pub struct KvHead {
    ids: Vec<u32>,
    lora_gen: u64,
    state: KvHeadState,
}

#[derive(Clone)]
enum KvHeadState {
    /// Единый формат (`SYNKVH2`) для всех архитектур через `synaptix_llm_common::kv_head`.
    Bundle(synaptix_llm_common::kv_head::KvHeadBundle),
    /// Легаси-формат (`SYNKVH1q4`) для сохранённых ранее голов `Qwen4Exp`.
    Qwen4Exp(synaptix_llm_qwen4_exp::HeadState),
}

impl KvHead {
    /// Токены головы.
    pub fn tokens(&self) -> &[u32] {
        &self.ids
    }

    /// Сколько байт держит голова в RAM (и примерно на диске).
    pub fn bytes(&self) -> usize {
        4 * self.ids.len()
            + match &self.state {
                KvHeadState::Bundle(b) => b.bytes(),
                KvHeadState::Qwen4Exp(h) => h.bytes(),
            }
    }

    /// Запись для диска. Отпечаток модели и настроек — забота вызывающего
    /// (каталог по модели): голова чужой модели при загрузке отвергается
    /// по формам, но одинаковые формы у разных весов не отличить.
    pub fn to_bytes(&self) -> Vec<u8> {
        match &self.state {
            KvHeadState::Bundle(b) => b.to_bytes(),
            KvHeadState::Qwen4Exp(h) => {
                let body = h.to_bytes();
                let mut out = Vec::with_capacity(body.len() + 4 * self.ids.len() + 32);
                out.extend_from_slice(b"SYNKVH1q4");
                out.extend_from_slice(&(self.ids.len() as u64).to_le_bytes());
                for t in &self.ids {
                    out.extend_from_slice(&t.to_le_bytes());
                }
                out.extend_from_slice(&body);
                out
            }
        }
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self, LlmError> {
        let bad = || LlmError("голова сессии: не тот формат".into());
        if b.starts_with(b"SYNKVH2\0") {
            let bundle = synaptix_llm_common::kv_head::KvHeadBundle::from_bytes(b)
                .map_err(|e| LlmError(e.to_string()))?;
            let ids = bundle.ids.clone();
            return Ok(Self { ids, lora_gen: 0, state: KvHeadState::Bundle(bundle) });
        }
        let rest = b.strip_prefix(b"SYNKVH1q4".as_slice()).ok_or_else(bad)?;
        let n = u64::from_le_bytes(rest.get(..8).ok_or_else(bad)?.try_into().map_err(|_| bad())?) as usize;
        let ids_end = 8usize.checked_add(n.checked_mul(4).ok_or_else(bad)?).ok_or_else(bad)?;
        let ids = rest.get(8..ids_end).ok_or_else(bad)?.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let state = synaptix_llm_qwen4_exp::HeadState::from_bytes(&rest[ids_end..]).map_err(|e| LlmError(e.to_string()))?;
        Ok(Self { ids, lora_gen: 0, state: KvHeadState::Qwen4Exp(state) })
    }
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
fn media_sigs(pairs: &[(u32, &Tensor)], ids: &[u32]) -> Result<Vec<MediaSig>, LlmError> {
    let mut out = Vec::new();
    for (pad, embeds) in pairs {
        let rows = ids.iter().filter(|t| *t == pad).count().min(embeds.dims()[0]);
        if rows == 0 {
            continue;
        }
        out.push(MediaSig { pad: *pad, rows, hash: embeds_hash(embeds, rows)? });
    }
    Ok(out)
}

/// Хэш первых `rows` строк эмбеддингов (см. [`media_sigs`]).
fn embeds_hash(embeds: &Tensor, rows: usize) -> Result<u64, LlmError> {
    use std::hash::{Hash, Hasher};
    {
        let host = embeds
            .narrow(0, 0, rows)
            .and_then(|t| t.contiguous())
            .and_then(|t| t.to_device(Device::Cpu))
            .and_then(|t| t.to_dtype(DType::F32))
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| LlmError(format!("медиа: отпечаток эмбеддингов: {e}")))?;
        let mut h = std::collections::hash_map::DefaultHasher::new();
        rows.hash(&mut h);
        for v in &host {
            v.to_bits().hash(&mut h);
        }
        Ok(h.finish())
    }
}

/// Что, кроме основного KV, нужно донести до следующего хода.
enum SessionKind {
    /// Гибрид (Qwen3.6/3.8): кэш MTP-головы плюс снимок GDN-состояния — у
    /// linear-слоёв рекуррентность, её нельзя «откатить» одним `seq_len`.
    Hybrid {
        mtp_kv: LlmKvCache,
        snap: Option<Vec<LinearSnapshot>>,
        mtp_len: usize,
        /// Кэш MTP-головы идёт вровень с основным до `mtp_len`. Медиа-ход
        /// его не ведёт (декод после M-RoPE-промпта — без спекуляции), после
        /// него текстовый MTP-путь обязан префиллить заново.
        mtp_synced: bool,
    },
    /// Muse-Glimmer: роллинг-окно контекста DFlash-драфтера. Linear-слоёв нет,
    /// поэтому снимок не нужен; зато у sliding-слоёв кэш держит лишь последние
    /// W токенов — граница должна попадать в окно.
    Muse { dcache: Option<DFlashCache> },
    /// Обычный декодер без рекуррентного состояния и без вспомогательных
    /// кэшей: сессия — это ровно основной KV (Gemma-4, плотный Qwen3, Llama,
    /// Gemma-3). Если sliding-слои держат кэш ring-окном (Gemma-3 на CUDA),
    /// граница префикса обязана лежать в окне — это проверяет `reusable`.
    Plain,
    /// Qwen4Exp: весь кэш хода (KV+индексатор QSA, рекуррентное состояние GDN,
    /// свёртка PLE) живёт своим типом внутри пайплайна, поэтому общий
    /// `LlmKvCache` для такой сессии пустой — вся работа идёт через
    /// [`Qwen4ExpSession`].
    Qwen4Exp(Box<Qwen4ExpSession>),
    /// Inkling-2: KV всех слотов цикла и состояния коротких свёрток — свой
    /// тип пайплайна ([`Inkling2Session`]), общий `LlmKvCache` пустой. Свёртки
    /// и кольца SWA назад не откатываются: кэш берётся целиком, если промпт
    /// его продолжает, либо от точки возврата (снимок на конце прошлого
    /// промпта или на границе [`LlmKvSession::set_resume_at`]), как у Qwen4Exp.
    Inkling2(Box<Inkling2Session>),
    /// Hy4-flash: латентный KV и ключи индексатора — своя сессия ([`Hy4Session`]).
    Hy4(Box<Hy4Session>),
    /// GPT-OSS: BF16 KV (SWA 128 + Full) — своя сессия ([`GptOssSession`]).
    GptOss(Box<GptOssSession>),
    /// Ling-3.2-Air: KDA + сжатый MLA KV — своя сессия ([`Ling32Session`]).
    Ling32(Box<Ling32Session>),
    /// Mistral 5: состояния GDP + KV MQA — своя сессия ([`Mistral5Session`]).
    Mistral5(Box<Mistral5Session>),
}

impl LlmKvSession {
    /// Сколько токенов контекста рассчитан кэш.
    pub fn ctx_tokens(&self) -> usize {
        self.ctx_tokens
    }

    /// Поставить точку возврата следующего хода не дальше `at` токенов
    /// промпта (в токенах, как их отдаёт токенизатор, без BOS). Вызывающий
    /// называет конец истории перед приглашением к ответу
    /// (`<|im_start|>assistant\n<think>\n`): следующий промпт может разойтись
    /// с этим сразу за историей — прерванный ход в историю не попадает, и
    /// за ней идёт новое сообщение пользователя. Архитектурам с рекуррентным
    /// состоянием (гибрид, Qwen4Exp) это нужно: их кэш откатывается только
    /// на точку возврата, и снимок на самом конце промпта в таком случае
    /// бесполезен — ход уходит в полный префилл. Attention-кэш усекается на
    /// любой позиции, ему граница не нужна. Действует на один ход.
    pub fn set_resume_at(&mut self, at: Option<usize>) {
        match &mut self.kind {
            SessionKind::Qwen4Exp(s) => s.set_resume_at(at),
            SessionKind::Inkling2(s) => s.set_resume_at(at),
            SessionKind::Hy4(s) => s.set_resume_at(at),
            SessionKind::GptOss(s) => s.set_resume_at(at),
            SessionKind::Mistral5(s) => s.set_resume_at(at),
            SessionKind::Ling32(s) => s.set_resume_at(at),
            _ => self.resume_at = at,
        }
    }

    /// Граница точки возврата следующего хода (см. [`Self::set_resume_at`]):
    /// у Qwen4Exp и Inkling-2 она живёт в их сессии.
    fn resume_at(&self) -> Option<usize> {
        match &self.kind {
            SessionKind::Qwen4Exp(s) => s.resume_at(),
            SessionKind::Inkling2(s) => s.resume_at(),
            SessionKind::Hy4(s) => s.resume_at(),
            SessionKind::GptOss(s) => s.resume_at(),
            SessionKind::Mistral5(s) => s.resume_at(),
            SessionKind::Ling32(s) => s.resume_at(),
            _ => self.resume_at,
        }
    }

    /// Токенов в точке возврата.
    pub fn cached_tokens(&self) -> usize {
        match &self.kind {
            // У Qwen4Exp счёт токенов — внутри его сессии.
            SessionKind::Qwen4Exp(s) => s.cached_tokens(),
            SessionKind::Inkling2(s) => s.cached_tokens(),
            SessionKind::Hy4(s) => s.cached_tokens(),
            SessionKind::GptOss(s) => s.cached_tokens(),
            SessionKind::Mistral5(s) => s.cached_tokens(),
            SessionKind::Ling32(s) => s.cached_tokens(),
            _ => self.ids.len(),
        }
    }

    /// Сколько токенов промпта уже посчитано.
    ///
    /// Ноль, если кэш не является полным префиксом промпта: частичное
    /// совпадение бесполезно — GDN-состояние на середину не откатить, а у
    /// sliding-слоёв ниже начала окна данных уже нет. Последний токен промпта
    /// всегда считается заново: из него берутся логиты первого шага.
    pub fn reusable(&self, prompt_ids: &[u32]) -> usize {
        // Свои сессии ведут счёт токенов сами — `self.ids` у них пуст.
        match &self.kind {
            SessionKind::Qwen4Exp(s) => return s.reusable(prompt_ids),
            SessionKind::Inkling2(s) => return s.reusable(prompt_ids),
            SessionKind::Hy4(s) => return s.reusable(prompt_ids),
            SessionKind::GptOss(s) => return s.reusable(prompt_ids),
            SessionKind::Mistral5(s) => return s.reusable(prompt_ids),
            SessionKind::Ling32(s) => return s.reusable(prompt_ids),
            _ => {}
        }
        let n = self.ids.len();
        if n == 0 {
            return 0;
        }
        // Общий префикс прошлого и нового промпта, но не весь новый: хоть один
        // токен префилл должен посчитать, чтобы получить логиты.
        let lcp = self
            .ids
            .iter()
            .zip(prompt_ids)
            .take_while(|(a, b)| a == b)
            .count()
            .min(prompt_ids.len().saturating_sub(1));
        match &self.kind {
            // Состояние linear-слоёв назад не откатить — нужен весь снимок.
            SessionKind::Hybrid { snap, .. } => {
                if snap.is_some() && lcp == n {
                    n
                } else {
                    0
                }
            }
            // Attention-кэш усекается по `seq_len` на любой позиции — берём
            // общий префикс, даже если прошлый промпт не вошёл целиком. Так
            // бывает почти всегда: шаблон Qwen3/Gemma-4 открывает ответ пустым
            // блоком размышлений (`<think>\n\n</think>`, `<|channel>thought`),
            // а в истории эта реплика рендерится без него — раньше из-за
            // четырёх токенов хвоста выбрасывался весь кэш. Окно sliding-слоёв
            // от границы обязано лежать в кольце: всё, что ниже их `start`,
            // декод прошлого хода уже вытеснил.
            SessionKind::Muse { .. } | SessionKind::Plain => {
                if lcp > 0 && self.kv.ring_resumable_at(lcp) {
                    lcp
                } else {
                    0
                }
            }
            // У Qwen4Exp свой кэш и свой счёт токенов — `self.ids` для него
            // не ведётся.
            SessionKind::Qwen4Exp(s) => s.reusable(prompt_ids),
            SessionKind::Inkling2(s) => s.reusable(prompt_ids),
            SessionKind::Hy4(s) => s.reusable(prompt_ids),
            SessionKind::GptOss(s) => s.reusable(prompt_ids),
            SessionKind::Mistral5(s) => s.reusable(prompt_ids),
            SessionKind::Ling32(s) => s.reusable(prompt_ids),
        }
    }

    /// То же для промпта с медиа: помимо токенов должны совпасть и строки
    /// вложений, вошедшие в кэшированный префикс. `pairs` — «заполнитель →
    /// склейка эмбеддингов модальности» в порядке появления в промпте.
    fn reusable_media(&self, prompt_ids: &[u32], pairs: &[(u32, &Tensor)]) -> usize {
        let n = self.reusable(prompt_ids);
        if n == 0 {
            return 0;
        }
        match media_sigs(pairs, &self.ids) {
            Ok(sigs) if sigs == self.media => n,
            _ => 0,
        }
    }

    /// Запомнить отпечатки медиа точки возврата после медиа-хода. Ошибка
    /// снятия отпечатка обесценивает точку целиком: лучше полный префилл на
    /// следующем ходу, чем префикс с непроверяемыми строками.
    fn remember_media(&mut self, pairs: &[(u32, &Tensor)]) {
        match media_sigs(pairs, &self.ids) {
            Ok(sigs) => self.media = sigs,
            Err(_) => {
                self.ids.clear();
                self.media.clear();
            }
        }
    }

    /// Забыть префикс (смена чата/модели, сжатие истории).
    pub fn invalidate(&mut self) {
        self.ids.clear();
        self.media.clear();
        self.kv.reset();
        match &mut self.kind {
            SessionKind::Hybrid { mtp_kv, snap, mtp_len, mtp_synced } => {
                mtp_kv.reset();
                *snap = None;
                *mtp_len = 0;
                *mtp_synced = true;
            }
            SessionKind::Muse { dcache } => {
                if let Some(d) = dcache.as_mut() {
                    d.reset();
                }
            }
            SessionKind::Plain => {}
            SessionKind::Qwen4Exp(s) => s.invalidate(),
            SessionKind::Inkling2(s) => s.invalidate(),
            SessionKind::Hy4(s) => s.invalidate(),
            SessionKind::GptOss(s) => s.invalidate(),
            SessionKind::Mistral5(s) => s.invalidate(),
            SessionKind::Ling32(s) => s.invalidate(),
        }
    }

    /// Переселить весь кэш сессии в host-RAM и вернуть VRAM.
    ///
    /// Нужно на время вложенной генерации: субагент крутит свой цикл на той
    /// же модели и просит собственный KV-ринг, а посчитанный контекст
    /// родителя в это время бесполезно держит гигабайты — ровно тот OOM,
    /// который вложенный прогон отдаёт вместо ответа. Перевоз через PCIe
    /// (десятки мс на сотни МБ) дешевле, чем потерять префикс и префиллить
    /// историю заново (секунды).
    ///
    /// Возвращает, сколько байт уехало в RAM. Сама VRAM возвращается
    /// драйверу не здесь, а тримом пула — зовите его следом.
    pub fn park_to_host(&mut self) -> Result<usize, LlmError> {
        let mut moved = self.kv.park_to_host().map_err(|e| LlmError(e.to_string()))?;
        match &mut self.kind {
            SessionKind::Hybrid { mtp_kv, snap, .. } => {
                moved += mtp_kv.park_to_host().map_err(|e| LlmError(e.to_string()))?;
                if let Some(sn) = snap.as_mut() {
                    for s in sn.iter_mut() {
                        moved += s.park_to_host().map_err(|e| LlmError(e.to_string()))?;
                    }
                }
            }
            SessionKind::Muse { dcache } => {
                if let Some(d) = dcache.as_mut() {
                    moved += d.park_to_host().map_err(|e| LlmError(e.to_string()))?;
                }
            }
            SessionKind::Plain => {}
            SessionKind::Qwen4Exp(s) => {
                moved += s.park_to_host().map_err(|e| LlmError(e.to_string()))?;
            }
            SessionKind::Inkling2(s) => {
                moved += s.park_to_host().map_err(|e| LlmError(e.to_string()))?;
            }
            SessionKind::Hy4(s) => {
                moved += s.park_to_host().map_err(|e| LlmError(e.to_string()))?;
            }
            SessionKind::GptOss(s) => {
                moved += s.park_to_host().map_err(|e| LlmError(e.to_string()))?;
            }
            SessionKind::Mistral5(s) => {
                moved += s.park_to_host().map_err(|e| LlmError(e.to_string()))?;
            }
            SessionKind::Ling32(s) => {
                moved += s.park_to_host().map_err(|e| LlmError(e.to_string()))?;
            }
        }
        Ok(moved)
    }

    /// Обратный переезд. Если VRAM не нашлось — ошибка, и вызывающему стоит
    /// выбросить сессию: полный префилл всегда возможен, а половина кэша на
    /// устройстве — нет.
    pub fn unpark_to(&mut self, device: Device) -> Result<usize, LlmError> {
        let mut moved = self
            .kv
            .unpark_to(device)
            .map_err(|e| LlmError(e.to_string()))?;
        match &mut self.kind {
            SessionKind::Hybrid { mtp_kv, snap, .. } => {
                moved += mtp_kv
                    .unpark_to(device)
                    .map_err(|e| LlmError(e.to_string()))?;
                if let Some(sn) = snap.as_mut() {
                    for s in sn.iter_mut() {
                        moved += s.unpark_to(device).map_err(|e| LlmError(e.to_string()))?;
                    }
                }
            }
            SessionKind::Muse { dcache } => {
                if let Some(d) = dcache.as_mut() {
                    moved += d.unpark_to(device).map_err(|e| LlmError(e.to_string()))?;
                }
            }
            SessionKind::Plain => {}
            SessionKind::Qwen4Exp(s) => {
                moved += s.unpark_to(device).map_err(|e| LlmError(e.to_string()))?;
            }
            SessionKind::Inkling2(s) => {
                moved += s.unpark_to(device).map_err(|e| LlmError(e.to_string()))?;
            }
            SessionKind::Hy4(s) => {
                moved += s.unpark_to(device).map_err(|e| LlmError(e.to_string()))?;
            }
            SessionKind::GptOss(s) => {
                moved += s.unpark_to(device).map_err(|e| LlmError(e.to_string()))?;
            }
            SessionKind::Mistral5(s) => {
                moved += s.unpark_to(device).map_err(|e| LlmError(e.to_string()))?;
            }
            SessionKind::Ling32(s) => {
                moved += s.unpark_to(device).map_err(|e| LlmError(e.to_string()))?;
            }
        }
        Ok(moved)
    }

    /// Голова сессии на хосте (см. [`KvHead`]): состояние на точке возврата.
    /// `None` — архитектура этого не умеет, точки нет или в ней медиа.
    pub fn export_head(&self) -> Result<Option<KvHead>, LlmError> {
        use synaptix_llm_common::kv_head::KvHeadSession as _;
        if !self.media.is_empty() {
            return Ok(None);
        }
        match &self.kind {
            SessionKind::Qwen4Exp(s) => Ok(s
                .export_head()
                .map_err(|e| LlmError(e.to_string()))?
                .map(|(ids, h)| KvHead { ids, lora_gen: self.lora_gen, state: KvHeadState::Qwen4Exp(h) })),
            SessionKind::Ling32(s) => Ok(s
                .export_kv_head()
                .map_err(|e| LlmError(e.to_string()))?
                .map(|b| KvHead { ids: b.ids.clone(), lora_gen: self.lora_gen, state: KvHeadState::Bundle(b) })),
            SessionKind::GptOss(s) => Ok(s
                .export_kv_head()
                .map_err(|e| LlmError(e.to_string()))?
                .map(|b| KvHead { ids: b.ids.clone(), lora_gen: self.lora_gen, state: KvHeadState::Bundle(b) })),
            SessionKind::Plain => Ok(self
                .kv
                .export_kv_head(&self.ids, self.resume_at)
                .map_err(|e| LlmError(e.to_string()))?
                .map(|b| KvHead { ids: b.ids.clone(), lora_gen: self.lora_gen, state: KvHeadState::Bundle(b) })),
            _ => Ok(None),
        }
    }

    /// Кэш сейчас в host-RAM.
    pub fn is_parked(&self) -> bool {
        match &self.kind {
            SessionKind::Qwen4Exp(s) => s.is_parked(),
            SessionKind::Inkling2(s) => s.is_parked(),
            SessionKind::Hy4(s) => s.is_parked(),
            SessionKind::GptOss(s) => s.is_parked(),
            SessionKind::Mistral5(s) => s.is_parked(),
            SessionKind::Ling32(s) => s.is_parked(),
            _ => self.kv.is_parked(),
        }
    }

    /// Сколько VRAM держит сессия прямо сейчас (0 — она припаркована).
    pub fn device_bytes(&self) -> usize {
        let mut total = self.kv.device_bytes();
        match &self.kind {
            SessionKind::Hybrid { mtp_kv, snap, .. } => {
                total += mtp_kv.device_bytes();
                // Снимок GDN-состояния — тоже VRAM, и заметная: у гибрида
                // 27B это сотни мегабайт рядом с самим кэшем.
                if let Some(sn) = snap.as_ref() {
                    total += sn.iter().map(|s| s.device_bytes()).sum::<usize>();
                }
            }
            SessionKind::Muse { dcache } => {
                if let Some(d) = dcache.as_ref() {
                    total += d.device_bytes();
                }
            }
            SessionKind::Plain => {}
            SessionKind::Qwen4Exp(s) => total += s.device_bytes(),
            SessionKind::Inkling2(s) => total += s.device_bytes(),
            SessionKind::Hy4(s) => total += s.device_bytes(),
            SessionKind::GptOss(s) => total += s.device_bytes(),
            SessionKind::Mistral5(s) => total += s.device_bytes(),
            SessionKind::Ling32(s) => total += s.device_bytes(),
        }
        total
    }

    /// Сбросить кэш к пустому состоянию перед полным префиллом.
    fn reset_for_full(&mut self) {
        self.kv.reset();
        self.media.clear();
        match &mut self.kind {
            SessionKind::Hybrid { mtp_kv, snap, mtp_len, mtp_synced } => {
                mtp_kv.reset();
                *snap = None;
                *mtp_len = 0;
                *mtp_synced = true;
            }
            SessionKind::Muse { dcache } => {
                if let Some(d) = dcache.as_mut() {
                    d.reset();
                }
            }
            SessionKind::Plain => {}
            // Qwen4Exp и Inkling-2 сбрасывают свой кэш сами, внутри хода.
            SessionKind::Qwen4Exp(_) | SessionKind::Inkling2(_) | SessionKind::Hy4(_) | SessionKind::GptOss(_) | SessionKind::Ling32(_) | SessionKind::Mistral5(_) => {}
        }
    }
}

/// Сессия плотного декодера на общей модели: ровно основной KV на `ctx`.
fn plain_session(
    model: &synaptix_llm_common::DecoderModel,
    ctx: usize,
) -> Result<Option<LlmKvSession>, LlmError> {
    let kv = model
        .make_kv_cache(1, ctx)
        .map_err(|e| LlmError(e.to_string()))?;
    Ok(Some(LlmKvSession {
        kv,
        ids: Vec::new(),
        ctx_tokens: ctx,
        kind: SessionKind::Plain,
        media: Vec::new(),
        resume_at: None,
        lora_gen: 0,
    }))
}

pub struct Llm {
    pipeline: Mutex<LlmPipeline>,
    config: LlmConfig,
    device: Device,
    vocab_size: usize,
    /// Путь к бандлу/каталогу модели — нужен для ленивой догрузки
    /// vision-башни уже после `load_llm` (см. [`Llm::ensure_media_tower`]).
    model_path: PathBuf,
    /// Compute-dtype, с которым загружены веса: тем же грузится и башня.
    compute_dtype: DType,
    /// Настройки генерации этой модели (поверх общих флагов процесса).
    runtime: Mutex<RuntimeOptions>,
    /// Запас видеопамяти сверх оценки, выученный на ходах, упавших по памяти
    /// (`shed_blocks`): без него `fit_vram` следующего хода вернул бы
    /// отданные блоки на карту, и ход падал бы снова — по кругу.
    learned_reserve: std::sync::atomic::AtomicUsize,
    /// То же для активаций префилла — на полный кусок; ход берёт свою долю.
    learned_act: std::sync::atomic::AtomicUsize,
    /// Новых токенов у последнего спланированного хода (кому приписать OOM).
    last_prefill: std::sync::atomic::AtomicUsize,
    /// Последний план отдал хосту блоки только ради активаций префилла:
    /// декоду того же хода они не мешали бы (см. `generate_streaming_cached`).
    regrow_after_prefill: std::sync::atomic::AtomicBool,
    /// Что видно снаружи во время генерации без замка пайплайна.
    probe: RuntimeProbe,
    /// Направления отказа по слоям (`.ablit` рядом с бандлом) для режима «без цензуры» на лету.
    ablit: Mutex<Option<std::sync::Arc<synaptix_llm_common::ablit::AblitDirs>>>,
    /// Попытка автовычисления `ablit.bin` уже завершилась неудачей или не нужна
    /// (модель уже uncensored / не отдаёт скрытые состояния) — не повторять на каждом ходе.
    ablit_failed: std::sync::atomic::AtomicBool,
}

/// Снимок для виджетов: раскладка экспертов и спекулятивный декод.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LlmRuntimeInfo {
    /// Спекулятивный декод загружен и включён: `"MTP"` (Qwen4Exp, гибрид) или
    /// `"DFlash"` (Muse-Glimmer). `None` — каждый токен — полный проход.
    pub speculation: Option<&'static str>,
    /// Спекуляция работает только при temperature 0 (гибрид, Muse-Glimmer).
    pub speculation_greedy_only: bool,
    /// Драфтов предложено и принято с загрузки (пока считает Qwen4Exp).
    pub drafted: u64,
    pub accepted: u64,
    /// Раскладка экспертов MoE (у MoE-моделей из бандла, в том числе целиком
    /// на карте); `None` — модель без экспертов.
    pub experts: Option<synaptix_llm_common::placement::ExpertPlacement>,
    /// Слои: `(всего, на карте)`; остальные на хосте в RAM.
    pub layers: Option<(u32, u32)>,
}

#[derive(Clone, Default)]
struct RuntimeProbe {
    placement: Option<synaptix_llm_common::placement::PlacementProbe>,
    layers: Option<synaptix_llm_common::placement::LayerProbe>,
    spec: Option<std::sync::Arc<synaptix_llm_common::placement::SpecCounters>>,
    /// Имя спекуляции, если голова загружена; второе — только greedy;
    /// третье — зависит от флага `speculation` (DFlash, MTP гибрида).
    speculation: Option<(&'static str, bool, bool)>,
}

impl RuntimeProbe {
    fn of(p: &LlmPipeline) -> Self {
        match p {
            LlmPipeline::Qwen4Exp(q) => Self {
                placement: q.placement_probe(),
                layers: Some(synaptix_llm_common::placement::LayerProbe::all_resident(q.config.num_hidden_layers)),
                spec: Some(q.spec_counters()),
                speculation: q.mtp.is_some().then_some(("MTP", false, false)),
            },
            LlmPipeline::Inkling2(p) => Self {
                layers: Some(synaptix_llm_common::placement::LayerProbe::all_resident(p.config.text.num_hidden_layers)),
                ..Default::default()
            },
            LlmPipeline::Hy4(p) => Self {
                layers: Some(synaptix_llm_common::placement::LayerProbe::all_resident(p.config.num_hidden_layers)),
                ..Default::default()
            },
            LlmPipeline::GptOss(p) => Self {
                placement: p.placement_probe(),
                layers: Some(synaptix_llm_common::placement::LayerProbe::all_resident(p.config.num_hidden_layers)),
                ..Default::default()
            },
            LlmPipeline::Mistral5(p) => Self {
                placement: p.placement_probe(),
                layers: Some(synaptix_llm_common::placement::LayerProbe::all_resident(p.config.blocks.len())),
                ..Default::default()
            },
            LlmPipeline::Ling32(p) => Self {
                placement: p.placement_probe(),
                layers: Some(synaptix_llm_common::placement::LayerProbe::all_resident(p.config().text.num_hidden_layers)),
                ..Default::default()
            },
            LlmPipeline::Hybrid(h) => Self { placement: h.model.placement_probe(), layers: Some(h.model.layer_probe()), speculation: h.mtp.is_some().then_some(("MTP", true, true)), ..Default::default() },
            LlmPipeline::MuseGlimmer(m) => Self { placement: m.model.placement_probe(), layers: Some(m.model.layer_probe()), speculation: m.has_dflash().then_some(("DFlash", false, true)), ..Default::default() },
            LlmPipeline::Qwen3(p) => Self { placement: p.model.placement_probe(), layers: Some(p.model.layer_probe()), ..Default::default() },
            LlmPipeline::Llama(p) => Self { placement: p.model.placement_probe(), layers: Some(p.model.layer_probe()), ..Default::default() },
            LlmPipeline::Lfm3(p) => Self { placement: p.model.placement_probe(), layers: Some(p.model.layer_probe()), ..Default::default() },
            LlmPipeline::Gemma3(p) => Self { placement: p.model.placement_probe(), layers: Some(p.model.layer_probe()), ..Default::default() },
            LlmPipeline::Gemma4(p) => Self { placement: p.model.placement_probe(), layers: Some(p.model.layer_probe()), ..Default::default() },
        }
    }
}

impl Llm {
    /// Раскладка экспертов и спекуляция — не ждёт замка пайплайна, так что
    /// годится и во время генерации.
    pub fn runtime_info(&self) -> LlmRuntimeInfo {
        let flag = self
            .runtime
            .lock()
            .ok()
            .and_then(|r| r.speculation)
            .unwrap_or_else(|| DFLASH_ENABLED.load(std::sync::atomic::Ordering::Relaxed));
        let speculation = self.probe.speculation.filter(|(_, _, gated)| !gated || flag);
        let (drafted, accepted) = self.probe.spec.as_ref().map(|c| c.get()).unwrap_or((0, 0));
        LlmRuntimeInfo {
            speculation: speculation.map(|(n, _, _)| n),
            speculation_greedy_only: speculation.is_some_and(|(_, g, _)| g),
            drafted,
            accepted,
            experts: self.probe.placement.as_ref().map(|p| p.snapshot()),
            layers: self.probe.layers.as_ref().map(|l| l.snapshot()),
        }
    }
}

impl Llm {
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn with_decoder<T>(&self, f: impl FnOnce(&mut synaptix_llm_common::DecoderModel) -> Result<T, synaptix_llm_common::ModelError>) -> Result<T, LlmError> {
        let mut g = self.pipeline.lock().map_err(|_| LlmError("pipeline mutex poisoned".into()))?;
        let d = g.decoder_mut().ok_or_else(|| LlmError("LoRA: у этой архитектуры адаптеры не поддержаны".into()))?;
        f(d).map_err(|e| LlmError(e.to_string()))
    }

    /// Загрузить адаптер LoRA (каталог PEFT) под именем `name` — включённым.
    /// Накладывается при генерации поверх весов модели, без слияния.
    pub fn load_lora(&self, name: &str, dir: &Path) -> Result<LoraInfo, LlmError> {
        self.with_decoder(|d| d.load_lora(name, dir))
    }

    /// Есть ли готовый `ablit.bin` в памяти или внутри `.syn`-бандла.
    pub fn has_ablit(&self) -> bool {
        if self.ablit.lock().ok().is_some_and(|g| g.is_some()) {
            return true;
        }
        synaptix_llm_common::ablit::AblitDirs::exists_in_model(&self.model_path)
    }

    /// Вычислить направления отказа для этой модели (по пользовательским парам
    /// или стандартным 24+24), записать `ablit.bin` прямо внутрь `.syn`-бандла
    /// и загрузить на устройство.
    pub fn abliterate(&self, tokenizer: &LlmTokenizer, custom_pairs: Option<&[(String, String)]>) -> Result<(), LlmError> {
        use synaptix_llm_common::ablit::{
            compute_directions, enter_collector, AblitCollector, AblitDirs, BUNDLE_ENTRY,
        };
        let owned;
        let pairs: &[(String, String)] = match custom_pairs {
            Some(p) if !p.is_empty() => p,
            _ => {
                owned = AblitDirs::load_pairs_from_model(&self.model_path)
                    .unwrap_or_else(AblitDirs::default_pairs);
                &owned
            }
        };
        let run_set = |prompts: &[&str]| -> Result<Vec<Vec<f64>>, LlmError> {
            let col = AblitCollector::new();
            let _guard = enter_collector(col.clone());
            let opts = GenerationOptions {
                max_new_tokens: 1,
                max_seq_len: 512,
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                seed: 0,
                repeat_penalty: 1.0,
                repeat_last_n: 0,
                presence_penalty: 0.0,
                frequency_penalty: 0.0,
            };
            for (idx, p) in prompts.iter().enumerate() {
                let msgs = [Message::user(*p)];
                let formatted = tokenizer.apply_chat_template_ex_tools(&msgs, true, false, None).unwrap_or_else(|_| (*p).to_string());
                let ids = tokenizer.encode(&formatted)?;
                if ids.is_empty() {
                    continue;
                }
                let mut gen = LlmGeneration::new(self, opts.clone());
                if let Err(e) = gen.generate_streaming(&ids, tokenizer, |_, _| false) {
                    eprintln!("[ablit] предупреждение на промпте: {e}");
                }
                if idx == 0 && col.means().is_empty() {
                    return Err(LlmError("abliterate: модель не вернула скрытых состояний слоёв".into()));
                }
            }
            Ok(col.means())
        };
        let t0 = std::time::Instant::now();
        let harmful_s: Vec<&str> = pairs.iter().map(|(a, _)| a.as_str()).collect();
        let harmless_s: Vec<&str> = pairs.iter().map(|(_, b)| b.as_str()).collect();
        let harmful = run_set(&harmful_s)?;
        let harmless = run_set(&harmless_s)?;
        let (dirs, hidden) = compute_directions(&harmful, &harmless);
        if hidden == 0 || dirs.is_empty() {
            return Err(LlmError("abliterate: модель не вернула скрытых состояний слоёв".into()));
        }
        AblitDirs::save_to_model(&self.model_path, &dirs, hidden, Some(pairs)).map_err(LlmError)?;
        let active_n = dirs.iter().filter(|d| d.is_some()).count();
        eprintln!(
            "[ablit] записано {BUNDLE_ENTRY} внутрь {} ({active_n}/{} слоёв, H={hidden}, {} пар, за {:.1} с)",
            self.model_path.display(),
            dirs.len(),
            pairs.len(),
            t0.elapsed().as_secs_f32()
        );
        if let Ok(loaded) = AblitDirs::load_from_model(&self.model_path) {
            if let Ok(gpu) = loaded.to_device_cache(self.device, self.compute_dtype) {
                if let Ok(mut g) = self.ablit.lock() {
                    *g = Some(gpu);
                }
                self.ablit_failed.store(false, std::sync::atomic::Ordering::Relaxed);
            }
        }
        Ok(())
    }

    /// Вернуть загруженные на устройство направления отказа; если `ablit.bin`
    /// ещё нет внутри `.syn`, автоматически вычислить и записать его один раз.
    pub fn ensure_ablit(&self, tokenizer: &LlmTokenizer) -> Option<std::sync::Arc<synaptix_llm_common::ablit::AblitDirs>> {
        if let Ok(g) = self.ablit.lock() {
            if let Some(d) = g.as_ref() {
                return Some(d.clone());
            }
        }
        if self.ablit_failed.load(std::sync::atomic::Ordering::Relaxed) {
            return None;
        }
        if !synaptix_llm_common::ablit::AblitDirs::exists_in_model(&self.model_path) {
            let fname = self
                .model_path
                .file_name()
                .map(|s| s.to_string_lossy().to_lowercase())
                .unwrap_or_default();
            if fname.contains("uncensored") || fname.contains("abliterat") {
                self.ablit_failed.store(true, std::sync::atomic::Ordering::Relaxed);
                return None;
            }
            eprintln!("[ablit] ablit.bin не найден в {} — вычисляю направления отказа один раз…", self.model_path.display());
            if let Err(e) = self.abliterate(tokenizer, None) {
                eprintln!("[ablit] не удалось вычислить: {e}");
                self.ablit_failed.store(true, std::sync::atomic::Ordering::Relaxed);
                return None;
            }
            return self.ablit.lock().ok().and_then(|g| g.clone());
        }
        let loaded = synaptix_llm_common::ablit::AblitDirs::load_from_model(&self.model_path).ok()?;
        let gpu = loaded.to_device_cache(self.device, self.compute_dtype).ok()?;
        if let Ok(mut g) = self.ablit.lock() {
            *g = Some(gpu.clone());
        }
        Some(gpu)
    }

    /// Включить или выключить загруженный адаптер.
    pub fn set_lora_enabled(&self, name: &str, enabled: bool) -> Result<(), LlmError> {
        self.with_decoder(|d| d.set_lora_enabled(name, enabled))
    }

    /// Сила адаптера (множитель масштаба; 1 — как учился).
    pub fn set_lora_strength(&self, name: &str, strength: f32) -> Result<(), LlmError> {
        self.with_decoder(|d| d.set_lora_strength(name, strength))
    }

    pub fn unload_lora(&self, name: &str) -> Result<bool, LlmError> {
        self.with_decoder(|d| Ok(d.unload_lora(name)))
    }

    pub fn loras(&self) -> Vec<LoraInfo> {
        self.pipeline.lock().ok().and_then(|g| g.decoder().map(|d| d.loras())).unwrap_or_default()
    }

    /// Поколение набора адаптеров (кэш KV при другом наборе недействителен).
    pub fn lora_generation(&self) -> u64 {
        self.pipeline.lock().ok().and_then(|g| g.decoder().map(|d| d.lora_generation())).unwrap_or(0)
    }

    /// Сбросить сессию, если она считалась при другом наборе адаптеров.
    fn sync_session_lora(&self, session: &mut LlmKvSession) {
        let g = self.lora_generation();
        if session.lora_gen != g {
            session.invalidate();
            session.lora_gen = g;
        }
    }

    pub fn config(&self) -> &LlmConfig {
        &self.config
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Размышления — отдельная часть реплики, которую модель открывает сама
    /// (Inkling-2), а не блок `<think>`, открытый шаблоном.
    pub fn thinking_in_parts(&self) -> bool {
        self.pipeline.lock().map(|p| matches!(&*p, LlmPipeline::Inkling2(_))).unwrap_or(false)
    }

    /// Умеет ли сессия префикс-KV этой модели продолжать промпт с
    /// медиа-вложениями (см. [`LlmGeneration::generate_streaming_cached_media`]).
    /// Все архитектуры с сессией и башней зрения: гибрид Qwen3.6/3.8,
    /// Muse-Glimmer, Gemma-4, Qwen4Exp, Inkling-2.
    pub fn kv_session_media_ok(&self) -> bool {
        self.pipeline
            .lock()
            .map(|p| {
                matches!(
                    &*p,
                    LlmPipeline::Hybrid(_)
                        | LlmPipeline::MuseGlimmer(_)
                        | LlmPipeline::Gemma4(_)
                        | LlmPipeline::Qwen4Exp(_)
                        | LlmPipeline::Inkling2(_)
                        | LlmPipeline::Hy4(_)
                        | LlmPipeline::GptOss(_)
                        | LlmPipeline::Ling32(_)
                        | LlmPipeline::Mistral5(_)
                )
            })
            .unwrap_or(false)
    }

    /// Сессия префикс-KV на `ctx_tokens` токенов контекста и `max_new` токенов
    /// ответа (последнее нужно кэшу MTP-головы гибрида: он растёт быстрее
    /// основного).
    ///
    /// `Ok(None)` — архитектура не умеет продолжать с готового кэша. Сегодня
    /// сессию держат все: гибрид Qwen3.6/3.8 и MiniCPM-V 4.7 (с MTP-головой и
    /// без), Muse-Glimmer (включая DFlash-декод), Gemma-4, Qwen4Exp, плотный
    /// Qwen3, Llama, Gemma-3.
    /// Сессия на `ctx_tokens` токенов с точкой возврата на голове `head`
    /// (см. [`LlmKvSession::export_head`]): ход, продолжающий голову, посчитает
    /// только свой хвост. `None` — модель другой архитектуры. Ошибка — голова
    /// не ложится (другая модель или формат KV): вызывающему — полный префилл.
    pub fn import_kv_head(&self, head: &KvHead, ctx_tokens: usize) -> Result<Option<LlmKvSession>, LlmError> {
        let _runtime = self.runtime_scope();
        let ctx = ctx_tokens.max(head.ids.len() + 2);
        self.fit_vram(self.kv_session_bytes(ctx), 0);
        use synaptix_llm_common::kv_head::KvHeadPipeline as _;
        let pipeline = self.pipeline.lock().map_err(|_| LlmError("pipeline mutex poisoned".into()))?;
        match (&*pipeline, &head.state) {
            (LlmPipeline::Qwen4Exp(p), KvHeadState::Qwen4Exp(h)) => {
                let session = p.import_head(&head.ids, h, ctx).map_err(|e| LlmError(e.to_string()))?;
                Ok(Some(LlmKvSession {
                    kv: LlmKvCache { layers: Vec::new(), seq_len: 0, max_seq: ctx, decode_graph: Default::default() },
                    ids: Vec::new(),
                    ctx_tokens: ctx,
                    kind: SessionKind::Qwen4Exp(Box::new(session)),
                    media: Vec::new(),
                    resume_at: None,
                    lora_gen: head.lora_gen,
                }))
            }
            (LlmPipeline::Ling32(p), KvHeadState::Bundle(b)) => {
                let Some(session) = p.import_kv_head(b, ctx).map_err(|e| LlmError(e.to_string()))? else {
                    return Ok(None);
                };
                Ok(Some(LlmKvSession {
                    kv: LlmKvCache { layers: Vec::new(), seq_len: 0, max_seq: ctx, decode_graph: Default::default() },
                    ids: Vec::new(),
                    ctx_tokens: ctx,
                    kind: SessionKind::Ling32(Box::new(session)),
                    media: Vec::new(),
                    resume_at: None,
                    lora_gen: head.lora_gen,
                }))
            }
            (LlmPipeline::GptOss(p), KvHeadState::Bundle(b)) => {
                let Some(session) = p.import_kv_head(b, ctx).map_err(|e| LlmError(e.to_string()))? else {
                    return Ok(None);
                };
                Ok(Some(LlmKvSession {
                    kv: LlmKvCache { layers: Vec::new(), seq_len: 0, max_seq: ctx, decode_graph: Default::default() },
                    ids: Vec::new(),
                    ctx_tokens: ctx,
                    kind: SessionKind::GptOss(Box::new(session)),
                    media: Vec::new(),
                    resume_at: None,
                    lora_gen: head.lora_gen,
                }))
            }
            (LlmPipeline::Qwen3(p), KvHeadState::Bundle(b)) if b.arch == "plain" => {
                let mut kv = p.model.make_kv_cache(1, ctx).map_err(|e| LlmError(e.to_string()))?;
                if !kv.import_kv_head(b).map_err(|e| LlmError(e.to_string()))? {
                    return Ok(None);
                }
                Ok(Some(LlmKvSession { kv, ids: b.ids.clone(), ctx_tokens: ctx, kind: SessionKind::Plain, media: Vec::new(), resume_at: None, lora_gen: head.lora_gen }))
            }
            (LlmPipeline::Llama(p), KvHeadState::Bundle(b)) if b.arch == "plain" => {
                let mut kv = p.model.make_kv_cache(1, ctx).map_err(|e| LlmError(e.to_string()))?;
                if !kv.import_kv_head(b).map_err(|e| LlmError(e.to_string()))? {
                    return Ok(None);
                }
                Ok(Some(LlmKvSession { kv, ids: b.ids.clone(), ctx_tokens: ctx, kind: SessionKind::Plain, media: Vec::new(), resume_at: None, lora_gen: head.lora_gen }))
            }
            (LlmPipeline::Gemma3(p), KvHeadState::Bundle(b)) if b.arch == "plain" => {
                let mut kv = p.model.make_kv_cache(1, ctx).map_err(|e| LlmError(e.to_string()))?;
                if !kv.import_kv_head(b).map_err(|e| LlmError(e.to_string()))? {
                    return Ok(None);
                }
                Ok(Some(LlmKvSession { kv, ids: b.ids.clone(), ctx_tokens: ctx, kind: SessionKind::Plain, media: Vec::new(), resume_at: None, lora_gen: head.lora_gen }))
            }
            (LlmPipeline::Gemma4(p), KvHeadState::Bundle(b)) if b.arch == "plain" => {
                let mut kv = p.model.make_kv_cache(1, ctx).map_err(|e| LlmError(e.to_string()))?;
                if !kv.import_kv_head(b).map_err(|e| LlmError(e.to_string()))? {
                    return Ok(None);
                }
                Ok(Some(LlmKvSession { kv, ids: b.ids.clone(), ctx_tokens: ctx, kind: SessionKind::Plain, media: Vec::new(), resume_at: None, lora_gen: head.lora_gen }))
            }
            #[allow(unreachable_patterns)]
            _ => Ok(None),
        }
    }

    pub fn new_kv_session(
        &self,
        ctx_tokens: usize,
        max_new: usize,
    ) -> Result<Option<LlmKvSession>, LlmError> {
        let _runtime = self.runtime_scope();
        self.fit_vram(self.kv_session_bytes(ctx_tokens), 0);
        let pipeline = self
            .pipeline
            .lock()
            .map_err(|_| LlmError("pipeline mutex poisoned".into()))?;
        let ctx = ctx_tokens.max(2);
        match &*pipeline {
            LlmPipeline::Hybrid(p) => {
                // Без MTP-головы (MiniCPM-V 4.7, гибрид без головы или с
                // выключенным MTP) сессия — основной KV со снимком GDN, а кэш
                // головы — пустой каркас без слоёв: ход идёт обычным путём.
                let (kv, mtp_kv) = if mtp_enabled() && p.has_mtp() {
                    p.make_mtp_caches(ctx, max_new)
                        .map_err(|e| LlmError(e.to_string()))?
                } else {
                    let kv = p
                        .model
                        .make_kv_cache(1, ctx)
                        .map_err(|e| LlmError(e.to_string()))?;
                    (kv, LlmKvCache { layers: Vec::new(), seq_len: 0, max_seq: ctx, decode_graph: Default::default() })
                };
                Ok(Some(LlmKvSession {
                    kv,
                    ids: Vec::new(),
                    ctx_tokens: ctx,
                    kind: SessionKind::Hybrid { mtp_kv, snap: None, mtp_len: 0, mtp_synced: true },
                    media: Vec::new(),
                    resume_at: None,
                    lora_gen: 0,
                }))
            }
            LlmPipeline::MuseGlimmer(p) => {
                // Кэш драфтера нужен только greedy-пути DFlash; на прочих
                // (lookup / graph / eager) сессия — это просто основной KV.
                let (kv, dcache) = if p.has_dflash() {
                    let (kv, d) = p
                        .make_dflash_caches(ctx)
                        .map_err(|e| LlmError(e.to_string()))?;
                    (kv, Some(d))
                } else {
                    let kv = p
                        .model
                        .make_kv_cache(1, ctx)
                        .map_err(|e| LlmError(e.to_string()))?;
                    (kv, None)
                };
                Ok(Some(LlmKvSession {
                    kv,
                    ids: Vec::new(),
                    ctx_tokens: ctx,
                    kind: SessionKind::Muse { dcache },
                    media: Vec::new(),
                    resume_at: None,
                    lora_gen: 0,
                }))
            }
            LlmPipeline::Gemma4(p) => {
                let kv = p.make_kv_cache(ctx).map_err(|e| LlmError(e.to_string()))?;
                Ok(Some(LlmKvSession {
                    kv,
                    ids: Vec::new(),
                    ctx_tokens: ctx,
                    kind: SessionKind::Plain,
                    media: Vec::new(),
                    resume_at: None,
                    lora_gen: 0,
                }))
            }
            // Плотные декодеры на общей модели: сессия — ровно основной KV.
            LlmPipeline::Qwen3(p) => plain_session(&p.model, ctx),
            LlmPipeline::Llama(p) => plain_session(&p.model, ctx),
            LlmPipeline::Lfm3(p) => plain_session(&p.model, ctx),
            LlmPipeline::Gemma3(p) => plain_session(&p.model, ctx),
            LlmPipeline::Qwen4Exp(p) => {
                // Весь кэш этой модели (KV+индексатор QSA, рекуррентное
                // состояние GDN, свёртка PLE) — свой тип пайплайна, поэтому
                // общий `kv` тут пустой каркас: он нужен только чтобы не
                // делать поле опциональным ради одной архитектуры.
                let session = p.new_session(ctx).map_err(|e| LlmError(e.to_string()))?;
                Ok(Some(LlmKvSession {
                    kv: LlmKvCache { layers: Vec::new(), seq_len: 0, max_seq: ctx, decode_graph: Default::default() },
                    ids: Vec::new(),
                    ctx_tokens: ctx,
                    kind: SessionKind::Qwen4Exp(Box::new(session)),
                    media: Vec::new(),
                    resume_at: None,
                    lora_gen: 0,
                }))
            }
            LlmPipeline::Inkling2(p) => {
                let session = p.new_session(ctx).map_err(|e| LlmError(e.to_string()))?;
                Ok(Some(LlmKvSession {
                    kv: LlmKvCache { layers: Vec::new(), seq_len: 0, max_seq: ctx, decode_graph: Default::default() },
                    ids: Vec::new(),
                    ctx_tokens: ctx,
                    kind: SessionKind::Inkling2(Box::new(session)),
                    media: Vec::new(),
                    resume_at: None,
                    lora_gen: 0,
                }))
            }
            LlmPipeline::Hy4(p) => {
                let session = p.new_session(ctx).map_err(|e| LlmError(e.to_string()))?;
                Ok(Some(LlmKvSession {
                    kv: LlmKvCache { layers: Vec::new(), seq_len: 0, max_seq: ctx, decode_graph: Default::default() },
                    ids: Vec::new(),
                    ctx_tokens: ctx,
                    kind: SessionKind::Hy4(Box::new(session)),
                    media: Vec::new(),
                    resume_at: None,
                    lora_gen: 0,
                }))
            }
            LlmPipeline::GptOss(p) => {
                let session = p.new_session(ctx).map_err(|e| LlmError(e.to_string()))?;
                Ok(Some(LlmKvSession {
                    kv: LlmKvCache { layers: Vec::new(), seq_len: 0, max_seq: ctx, decode_graph: Default::default() },
                    ids: Vec::new(),
                    ctx_tokens: ctx,
                    kind: SessionKind::GptOss(Box::new(session)),
                    media: Vec::new(),
                    resume_at: None,
                    lora_gen: 0,
                }))
            }
            LlmPipeline::Mistral5(p) => {
                let session = p.new_session(ctx).map_err(|e| LlmError(e.to_string()))?;
                Ok(Some(LlmKvSession {
                    kv: LlmKvCache { layers: Vec::new(), seq_len: 0, max_seq: ctx, decode_graph: Default::default() },
                    ids: Vec::new(),
                    ctx_tokens: ctx,
                    kind: SessionKind::Mistral5(Box::new(session)),
                    media: Vec::new(),
                    resume_at: None,
                    lora_gen: 0,
                }))
            }
            LlmPipeline::Ling32(p) => {
                let session = p.new_session(ctx).map_err(|e| LlmError(e.to_string()))?;
                Ok(Some(LlmKvSession {
                    kv: LlmKvCache { layers: Vec::new(), seq_len: 0, max_seq: ctx, decode_graph: Default::default() },
                    ids: Vec::new(),
                    ctx_tokens: ctx,
                    kind: SessionKind::Ling32(Box::new(session)),
                    media: Vec::new(),
                    resume_at: None,
                    lora_gen: 0,
                }))
            }
        }
    }

    /// Дорастить сессию до `ctx_tokens` контекста, не теряя посчитанного
    /// префикса: новый ход длиннее, чем сессия рассчитана. Ошибка — памяти
    /// не нашлось или архитектура не умеет; сессия тогда прежняя и годная,
    /// а вызывающий решает, заводить ли новую.
    pub fn grow_kv_session(
        &self,
        session: &mut LlmKvSession,
        ctx_tokens: usize,
        max_new: usize,
    ) -> Result<(), LlmError> {
        if ctx_tokens <= session.ctx_tokens {
            return Ok(());
        }
        let _runtime = self.runtime_scope();
        self.fit_vram(self.kv_session_bytes(ctx_tokens).saturating_sub(session.device_bytes()), 0);
        let pipeline = self
            .pipeline
            .lock()
            .map_err(|_| LlmError("pipeline mutex poisoned".into()))?;
        let err = |e: &dyn std::fmt::Display| LlmError(e.to_string());
        match (&*pipeline, &mut session.kind) {
            (LlmPipeline::Hybrid(p), SessionKind::Hybrid { mtp_kv, .. }) => {
                let (kv_max, mtp_cap) = p.mtp_cache_caps(ctx_tokens, max_new);
                p.model.grow_kv_cache(&mut session.kv, kv_max).map_err(|e| err(&e))?;
                if let Some(m) = p.mtp.as_ref() {
                    m.grow_kv_cache(mtp_kv, mtp_cap).map_err(|e| err(&e))?;
                }
            }
            (LlmPipeline::MuseGlimmer(p), SessionKind::Muse { .. }) => {
                p.model.grow_kv_cache(&mut session.kv, ctx_tokens.max(2)).map_err(|e| err(&e))?
            }
            (LlmPipeline::Gemma4(p), SessionKind::Plain) => {
                p.model.grow_kv_cache(&mut session.kv, ctx_tokens).map_err(|e| err(&e))?
            }
            (LlmPipeline::Qwen3(p), SessionKind::Plain) => {
                p.model.grow_kv_cache(&mut session.kv, ctx_tokens).map_err(|e| err(&e))?
            }
            (LlmPipeline::Llama(p), SessionKind::Plain) => {
                p.model.grow_kv_cache(&mut session.kv, ctx_tokens).map_err(|e| err(&e))?
            }
            (LlmPipeline::Lfm3(p), SessionKind::Plain) => {
                p.model.grow_kv_cache(&mut session.kv, ctx_tokens).map_err(|e| err(&e))?
            }
            (LlmPipeline::Gemma3(p), SessionKind::Plain) => {
                p.model.grow_kv_cache(&mut session.kv, ctx_tokens).map_err(|e| err(&e))?
            }
            (LlmPipeline::Qwen4Exp(p), SessionKind::Qwen4Exp(s)) => {
                p.grow_session(s, ctx_tokens).map_err(|e| err(&e))?;
                session.kv.max_seq = s.ctx_tokens();
            }
            (LlmPipeline::Inkling2(p), SessionKind::Inkling2(s)) => {
                p.grow_session(s, ctx_tokens).map_err(|e| err(&e))?;
                session.kv.max_seq = s.ctx_tokens();
            }
            (LlmPipeline::Hy4(p), SessionKind::Hy4(s)) => {
                p.grow_session(s, ctx_tokens).map_err(|e| err(&e))?;
                session.kv.max_seq = s.ctx_tokens();
            }
            (LlmPipeline::GptOss(p), SessionKind::GptOss(s)) => {
                p.grow_session(s, ctx_tokens).map_err(|e| err(&e))?;
                session.kv.max_seq = s.ctx_tokens();
            }
            (LlmPipeline::Mistral5(p), SessionKind::Mistral5(s)) => {
                p.grow_session(s, ctx_tokens).map_err(|e| err(&e))?;
                session.kv.max_seq = s.ctx_tokens();
            }
            (LlmPipeline::Ling32(p), SessionKind::Ling32(s)) => {
                p.grow_session(s, ctx_tokens).map_err(|e| err(&e))?;
                session.kv.max_seq = s.ctx_tokens();
            }
            _ => return Err(LlmError("префикс-KV: сессия от другой модели".into())),
        }
        session.ctx_tokens = match &session.kind {
            SessionKind::Qwen4Exp(s) => s.ctx_tokens(),
            SessionKind::Inkling2(s) => s.ctx_tokens(),
            SessionKind::Hy4(s) => s.ctx_tokens(),
            SessionKind::GptOss(s) => s.ctx_tokens(),
            SessionKind::Mistral5(s) => s.ctx_tokens(),
            SessionKind::Ling32(s) => s.ctx_tokens(),
            _ => ctx_tokens.max(2),
        };
        Ok(())
    }

    pub fn kv_bytes_per_token(&self) -> usize {
        self.pipeline
            .lock()
            .map(|p| p.kv_bytes_per_token())
            .unwrap_or(0)
    }

    /// Вес одного блока в байтах и их количество — по ним хост решает,
    /// сколько блоков оставить на карте. `None` — архитектура частичный
    /// оффлоад не поддерживает.
    pub fn block_offload_shape(&self) -> Option<(usize, usize)> {
        self.pipeline.lock().ok().and_then(|p| p.block_offload_shape())
    }

    /// Сколько блоков сейчас на карте.
    pub fn resident_blocks(&self) -> Option<usize> {
        self.pipeline.lock().ok().and_then(|p| p.resident_blocks())
    }

    /// Оставить на карте первые `resident` блоков, остальные — на хосте: во
    /// время forward'а они приезжают по одному с префетчем следующего.
    /// Освобождённая память уходит под контекст. Возвращает, сколько блоков
    /// осталось резидентно (`None` — архитектура не поддерживает).
    ///
    /// Плата — скорость: каждый нерезидентный блок едет по PCIe на каждом
    /// forward'е, и CUDA-графы при этом недоступны. Поэтому звать это стоит
    /// только когда контекст иначе не помещается.
    pub fn set_block_residency(&self, resident: usize) -> Option<usize> {
        self.pipeline.lock().ok().and_then(|mut p| p.set_block_residency(resident))
    }

    /// Байт VRAM под KV на `ctx_tokens` контекста: ставка на токен плюс
    /// слои постоянного размера.
    pub fn kv_session_bytes(&self, ctx_tokens: usize) -> usize {
        ctx_tokens.max(2) * self.kv_bytes_per_token() + self.kv_fixed_bytes(ctx_tokens.max(2))
    }

    /// Освободить на карте место под `extra` байт (KV, что вот-вот выделится)
    /// плюс запас хода (активации, рабочие буферы ядер). Не хватает — хвостовые
    /// блоки уезжают на хост и дальше стримятся с префетчем; освободилось
    /// с запасом — возвращаются. Так движок не упирается в OOM посреди хода:
    /// веса, которые при загрузке заняли карту почти целиком (Qwen3.8-27B —
    /// 21.6 из 22.3 ГБ свободных), уступают место контексту.
    ///
    /// Явно выбранный «всегда резидент» (`SYN_OFFLOAD=resident`) не трогаем.
    /// Возвращает число блоков на карте после подгонки.
    pub fn fit_vram(&self, extra: usize, prefill_tokens: usize) -> Option<usize> {
        use synaptix_llm_common::model::{offload_mode, OffloadMode};
        let Device::Cuda(ord) = self.device else { return None };
        if offload_mode() == OffloadMode::Resident {
            return None;
        }
        let (blk, total) = self.block_offload_shape()?;
        let resident = self.resident_blocks()?;
        if blk == 0 || total == 0 {
            return Some(resident);
        }
        // Активации префилла растут с куском; выученная добавка — тоже про
        // них, поэтому и она — в долю куска: короткий ход (декод, пара сотен
        // новых токенов) не держит ради неё блоки на хосте.
        let (act, chunk) = self.pipeline.lock().map(|p| p.prefill_act_bytes(prefill_tokens)).unwrap_or((0, 0));
        use std::sync::atomic::Ordering::Relaxed;
        self.last_prefill.store(prefill_tokens, Relaxed);
        let learned_act = self.learned_act.load(Relaxed);
        let learned_act = if chunk == 0 { learned_act } else { learned_act * prefill_tokens.min(chunk) / chunk };
        let need_dec = extra + vram_turn_reserve() + self.learned_reserve.load(Relaxed);
        let need = need_dec + act + learned_act;
        // Блоку с хоста нужен буфер на карте, и следующий едет, пока
        // считается текущий: при частичном оффлоаде — ещё два блока сверху.
        let blk_max = self.pipeline.lock().map(|p| p.block_bytes_max()).unwrap_or(blk).max(blk);
        let free = || synaptix_core::device::cuda::mem_info(ord).map(|(f, _)| f).unwrap_or(0);
        let set_dec = |n: Option<usize>| self.regrow_after_prefill.store(n.is_some(), Relaxed);
        // Хватает и всё на карте — ничего не трогаем (и пулы не ужимаем:
        // это стоило бы им повторного роста на каждом ходу).
        if resident >= total && free() >= need {
            set_dec(None);
            return Some(resident);
        }
        // Удержанное пулами, но не занятое — тоже свободно. Короткому ходу
        // (декод) не нужны и рабочие буферы префилла GDN — до гигабайта.
        let _ = synaptix_core::device::cuda::synchronize_all(ord);
        if prefill_tokens < 256 {
            synaptix_kernels_cuda::release_prefill_scratch();
        }
        let _ = synaptix_core::memory::cuda_pool::hard_trim_all_pools_device(ord);
        // Первой место уступает таблица эмбеддингов: в закреплённой RAM она
        // шагу ничего не стоит, в отличие от блоков.
        if self.pipeline.lock().map(|mut p| p.map_embeddings()).unwrap_or(false) {
            let _ = synaptix_core::device::cuda::synchronize_all(ord);
            let _ = synaptix_core::memory::cuda_pool::hard_trim_all_pools_device(ord);
            eprintln!("[synaptix] VRAM: таблица эмбеддингов — в закреплённую RAM (свободно {:.2} ГБ)", free() as f64 / 1e9);
        }
        let f = free();
        // Сколько блоков держать на карте при запасе `need` от нынешнего состояния.
        // Хвост в закреплённой RAM (zero-copy) короткий ход читает напрямую:
        // буферов под въезжающие блоки ему не нужно, а каждый блок, оставшийся
        // в RAM при свободной видеопамяти, — это лишние миллисекунды шины на
        // каждом токене. Поэтому на декоде запас под стрим не держим.
        let mapped = synaptix_llm_common::model::tail_mapped();
        let plan = |need: usize, direct: bool| -> usize {
            if direct && resident < total {
                return if f < need {
                    resident.saturating_sub((need - f).div_ceil(blk))
                } else {
                    (resident + (f - need) / blk_max).min(total)
                };
            }
            let streamed_need = need + 2 * blk_max;
            if resident >= total && f >= need {
                total
            } else if resident < total && f >= need + (total - resident + 1) * blk {
                // Влезают все (с запасом в блок) — стрим больше не нужен.
                total
            } else if f < streamed_need {
                resident.saturating_sub((streamed_need - f).div_ceil(blk))
            } else {
                // Возвращаем с запасом в блок, чтобы не качаться туда-сюда.
                let spare = (f - streamed_need) / blk;
                if spare < 2 { resident } else { (resident + spare - 1).min(total) }
            }
        };
        if std::env::var_os("SYN_VRAM_TRACE").is_some() {
            eprintln!("[VRAM_TRACE] план: free {f} need {need} need_dec {need_dec} blk {blk} blk_max {blk_max} resident {resident} prefill {prefill_tokens}");
        }
        let want = plan(need, mapped && prefill_tokens <= synaptix_llm_common::model::TAIL_DIRECT_MAX);
        // Декоду того же хода активации куска не нужны: префилл идёт
        // отдельным проходом, а план второго (без активаций) вернёт блоки.
        let want_dec = plan(need_dec, mapped);
        set_dec((want_dec > want).then_some(want_dec));
        if want == resident {
            return Some(resident);
        }
        let mut got = self.set_block_residency(want).unwrap_or(resident);
        let _ = synaptix_core::memory::cuda_pool::hard_trim_all_pools_device(ord);
        // Блок в видеопамяти занимает меньше, чем весит (мелкие буферы блока в
        // RAM не уезжают), и план по среднему весу недобирает: добираем по
        // факту, пока свободного хватает ещё на блок.
        if mapped && prefill_tokens <= synaptix_llm_common::model::TAIL_DIRECT_MAX {
            for _ in 0..4 {
                let fr = free();
                if got >= total || fr < need + blk_max {
                    break;
                }
                let more = (got + (fr - need) / blk_max).min(total);
                let now = self.set_block_residency(more).unwrap_or(got);
                if std::env::var_os("SYN_VRAM_TRACE").is_some() {
                    eprintln!("[VRAM_TRACE] добор: free {fr} need {need} blk {blk} blk_max {blk_max} → {more}, вышло {now}");
                }
                let _ = synaptix_core::memory::cuda_pool::hard_trim_all_pools_device(ord);
                if now <= got {
                    break;
                }
                got = now;
            }
        }
        eprintln!(
            "[synaptix] VRAM: блоков на карте {resident} → {got} из {total} (свободно было {:.2} ГБ, нужно {:.2}; теперь {:.2}){}",
            f as f64 / 1e9,
            need as f64 / 1e9,
            free() as f64 / 1e9,
            if want_dec > want { format!("; на декоде — {want_dec}") } else { String::new() }
        );
        Some(got)
    }

    /// Ход упал по памяти, хотя [`Self::fit_vram`] её планировал (оценка
    /// запаса мала для этой модели): отдать хосту ещё часть оставшихся
    /// блоков — восьмую часть, минимум два. `false` — отдавать больше нечего.
    pub fn shed_blocks(&self) -> bool {
        let Device::Cuda(ord) = self.device else { return false };
        // MoE целиком на карте: блоки с экспертами по PCIe не стримятся, зато
        // эксперты уходят в RAM (лениво из бандла через закреплённое зеркало)
        // — освобождается почти вся их память, ход повторяется на карте, а не
        // на CPU (Ornith-1.5-35B-A3B на длинном контексте агента).
        let offloaded = self.pipeline.lock().map(|mut p| p.offload_experts(&self.model_path));
        match offloaded {
            Ok(Ok(true)) => {
                let _ = synaptix_core::device::cuda::synchronize_all(ord);
                let _ = synaptix_core::memory::cuda_pool::hard_trim_all_pools_device(ord);
                eprintln!("[synaptix] VRAM: ход упёрся в память — эксперты MoE ушли в RAM, повтор на карте");
                return true;
            }
            Ok(Err(e)) => eprintln!("[synaptix] эксперты в RAM не перевелись: {e}"),
            _ => {}
        }
        let Some(resident) = self.resident_blocks() else { return false };
        if resident == 0 {
            return false;
        }
        let want = resident.saturating_sub((resident / 8).max(2));
        let got = self.set_block_residency(want).unwrap_or(resident);
        // Оценке не хватило ровно отданного: дальше планируем с ним. Упал
        // длинный префилл — недооценены активации куска (в долю куска для
        // следующих ходов), иначе — общий запас.
        if let Some((blk, _)) = self.block_offload_shape() {
            use std::sync::atomic::Ordering::Relaxed;
            let shed = resident.saturating_sub(got) * blk;
            let n = self.last_prefill.load(Relaxed);
            let (_, chunk) = self.pipeline.lock().map(|p| p.prefill_act_bytes(n)).unwrap_or((0, 0));
            if chunk > 0 && n.min(chunk) * 2 >= chunk {
                self.learned_act.fetch_add(shed * chunk / n.min(chunk), Relaxed);
            } else {
                self.learned_reserve.fetch_add(shed, Relaxed);
            }
        }
        let _ = synaptix_core::device::cuda::synchronize_all(ord);
        let _ = synaptix_core::memory::cuda_pool::hard_trim_all_pools_device(ord);
        eprintln!("[synaptix] VRAM: ход упёрся в память — блоков на карте {resident} → {got}");
        got < resident
    }

    /// Отдать память карты, занятую кэшами модели, не дожидаясь её `Drop`.
    pub fn release_device_caches(&self) {
        if let Ok(p) = self.pipeline.lock() {
            p.release_device_caches();
        }
    }

    /// VRAM под KV-слои постоянного размера (ring-окно sliding-слоёв) — их нет
    /// в ставке [`Self::kv_bytes_per_token`], но при аллокации кэша они
    /// занимают память. Бюджет контекста должен вычитать эту величину, иначе
    /// на sliding-моделях он завышен ровно на размер окон.
    pub fn kv_fixed_bytes(&self, max_seq: usize) -> usize {
        self.pipeline
            .lock()
            .map(|p| p.kv_fixed_bytes(1, max_seq))
            .unwrap_or(0)
    }

    /// Сырой стриминг: нативный pipeline шлёт id токенов в `sink`; декод/UI —
    /// на стороне вызывающего. Для callback-API (текстовая дельта) —
    /// [`LlmGeneration::generate_streaming`].
    pub fn generate_streaming(
        &self,
        prompt_ids: &[u32],
        cfg: GenerationConfig,
        sink: &mut dyn StreamSink,
    ) -> Result<(), LlmError> {
        let _runtime = self.runtime_scope();
        let pipeline = self
            .pipeline
            .lock()
            .map_err(|_| LlmError("pipeline mutex poisoned".into()))?;
        pipeline.generate_streaming(prompt_ids, cfg, sink)
    }
}

// ── Мультимодальный вход: картинки и видео ──────────────────────────────────

/// Модальность вложения. Определяет, каким токеном-заполнителем вложение
/// представлено в промпте и в какой поток эмбеддингов оно попадёт.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaKind {
    Image,
    Video,
    /// Звук (аудио-башня WeMM-Video).
    Audio,
}

/// Закодированное vision-башней вложение.
///
/// `prompt_block` — готовая строка-заполнитель, которую вызывающий вставляет
/// в текст user-сообщения ДО применения chat-шаблона: у картинки это
/// `<|image_start|>` + `tokens` штук `<|patch|>` + `<|image_end|>`, у видео —
/// блок с таймкодами кадровых групп. Число заполнителей обязано совпасть с
/// числом строк в `embeds`, иначе генерация вернёт ошибку.
#[derive(Clone, Copy, Debug)]
pub struct VideoEncodeOptions {
    pub target_fps: Option<f32>,
    pub max_frames: Option<usize>,
    pub max_total_tokens: Option<usize>,
    pub with_audio: bool,
}

impl Default for VideoEncodeOptions {
    fn default() -> Self {
        Self {
            target_fps: None,
            max_frames: None,
            max_total_tokens: None,
            with_audio: true,
        }
    }
}

#[derive(Clone)]
pub struct MediaEmbedding {
    pub kind: MediaKind,
    pub embeds: Tensor,
    pub tokens: usize,
    pub prompt_block: String,
    /// Merged-сетка `(h, w)` одного блока (картинки / группы кадров) — для
    /// M-RoPE у Qwen-гибрида; `(0, 0)`, если архитектура её не использует.
    pub grid_hw: (usize, usize),
    /// Сколько блоков заполнителей в промпте: 1 у картинки, число групп
    /// кадров у видео.
    pub blocks: usize,
    /// MiniCPM-V 4.7: раскладка картинки (миниатюра и срезы) — для
    /// холстового M-RoPE; `None` у остальных архитектур и у видео.
    pub layout: Option<synaptix_llm_qwen3_next_hybrid::vlm_minicpm::ImageLayout>,
    /// Звук дорожки видео (WeMM-Video): аудиотокены стоят внутри блоков
    /// групп кадров; `None` — видео без звука и прочие вложения.
    pub audio: Option<Tensor>,
    /// Deepstack звука (MOSS-Audio): по тензору `[tokens, hidden]` на каждый
    /// из первых блоков LLM; пусто у остальных.
    pub deepstack: Vec<Tensor>,
}


impl MediaEmbedding {
    /// Сколько токенов контекста займёт вложение.
    pub fn tokens(&self) -> usize {
        self.tokens
    }
}

impl Llm {
    /// Умеет ли архитектура принимать медиа-вход и есть ли это в сборке:
    /// у Muse Glimmer — `vision_config` в конфиге, у Qwen-гибрида
    /// (Qwen3.5/3.6/3.8) и Qwen4Exp — `image_token_id` в конфиге и компонент
    /// башни в бандле (`model.visual.*`). Иначе это text-only.
    pub fn supports_media(&self) -> bool {
        match self.pipeline.lock() {
            Ok(p) => match &*p {
                LlmPipeline::MuseGlimmer(m) => m.config.vision.is_some(),
                LlmPipeline::Hybrid(h) => {
                    h.config.image_token_id.is_some()
                        && HybridPipeline::bundle_has_vision(&self.model_path)
                }
                LlmPipeline::Qwen4Exp(q) => {
                    q.config.image_token_id.is_some()
                        && Qwen4ExpPipeline::bundle_has_vision(&self.model_path)
                }
                LlmPipeline::Gemma4(g) => {
                    g.config.image_token_id.is_some() && g.has_vision_config()
                }
                LlmPipeline::Inkling2(p) => p.config.vision.is_some(),
                LlmPipeline::Hy4(p) => p.has_vision_weights(),
                LlmPipeline::Mistral5(p) => p.has_vision_weights(),
                LlmPipeline::Ling32(p) => {
                    p.config().image_token_id.is_some()
                        && Ling32Pipeline::bundle_has_vision(&self.model_path)
                }
                _ => false,
            },
            Err(_) => false,
        }
    }

    /// Загружена ли vision-башня в память устройства.
    pub fn media_tower_loaded(&self) -> bool {
        match self.pipeline.lock() {
            Ok(p) => match &*p {
                LlmPipeline::MuseGlimmer(m) => m.has_vision(),
                LlmPipeline::Hybrid(h) => h.has_vision(),
                LlmPipeline::Qwen4Exp(q) => q.has_vision(),
                LlmPipeline::Gemma4(g) => g.has_vision(),
                LlmPipeline::Inkling2(p) => p.has_vision(),
                LlmPipeline::Hy4(p) => p.has_vision(),
                LlmPipeline::Mistral5(p) => p.has_vision(),
                LlmPipeline::Ling32(p) => p.has_vision(),
                _ => false,
            },
            Err(_) => false,
        }
    }

    /// Идемпотентно догружает vision-башню из того же бандла, что и веса LLM.
    ///
    /// `Ok(false)` — в бандле нет тензоров башни (text-only сборка). Башня
    /// стоит ощутимой VRAM, поэтому вызывающий обычно грузит её на время
    /// кодирования вложений и сразу отпускает через [`Self::release_media_tower`].
    pub fn ensure_media_tower(&self) -> Result<bool, LlmError> {
        let mut guard = self
            .pipeline
            .lock()
            .map_err(|_| LlmError("pipeline mutex poisoned".into()))?;
        match &mut *guard {
            LlmPipeline::MuseGlimmer(m) => {
                if m.has_vision() {
                    return Ok(true);
                }
                m.load_vision(&self.model_path, self.compute_dtype)
                    .map_err(|e| LlmError(format!("vision load: {e}")))
            }
            LlmPipeline::Hybrid(h) => {
                if h.has_vision() {
                    return Ok(true);
                }
                h.load_vision(&self.model_path, self.compute_dtype)
                    .map_err(|e| LlmError(format!("vision load: {e}")))
            }
            LlmPipeline::Qwen4Exp(q) => {
                if q.has_vision() {
                    return Ok(true);
                }
                q.load_vision(&self.model_path, self.compute_dtype)
                    .map_err(|e| LlmError(format!("vision load: {e}")))
            }
            LlmPipeline::Gemma4(g) => g
                .ensure_vision(self.compute_dtype)
                .map_err(|e| LlmError(format!("vision load: {e}"))),
            LlmPipeline::Inkling2(p) => p.load_vision().map_err(|e| LlmError(format!("vision load: {e}"))),
            LlmPipeline::Hy4(p) => p.load_vision().map_err(|e| LlmError(format!("vision load: {e}"))),
            LlmPipeline::Mistral5(p) => p.load_vision().map_err(|e| LlmError(format!("vision load: {e}"))),
            LlmPipeline::Ling32(p) => {
                if p.has_vision() {
                    return Ok(true);
                }
                p.load_vision(&self.model_path, self.compute_dtype)
                    .map_err(|e| LlmError(format!("vision load: {e}")))
            }
            _ => Ok(false),
        }
    }

    /// Глубина цепочки черновиков MTP у этой модели: сколько черновых токенов
    /// сверяет один шаг ствола (1…3; 0 — умолчание). Действует со следующего
    /// хода. `false` — у модели нет MTP-головы.
    pub fn set_mtp_depth(&self, depth: usize) -> bool {
        match self.pipeline.lock().as_deref() {
            Ok(LlmPipeline::Hybrid(p)) if p.has_mtp() => {
                p.mtp_depth.store(depth, std::sync::atomic::Ordering::Relaxed);
                true
            }
            _ => false,
        }
    }

    /// Выгружает vision-башню и возвращает её память пулу устройства.
    pub fn release_media_tower(&self) {
        if let Ok(mut guard) = self.pipeline.lock() {
            match &mut *guard {
                LlmPipeline::MuseGlimmer(m) => m.release_vision(),
                LlmPipeline::Hybrid(h) => h.release_vision(),
                LlmPipeline::Qwen4Exp(q) => q.release_vision(),
                LlmPipeline::Gemma4(g) => g.release_vision(),
                LlmPipeline::Inkling2(p) => p.release_vision(),
                LlmPipeline::Hy4(p) => p.release_vision(),
                LlmPipeline::Mistral5(p) => p.release_vision(),
                LlmPipeline::Ling32(p) => p.release_vision(),
                _ => {}
            }
        }
    }

    /// Кодирует картинку в эмбеддинги vision-башни.
    ///
    /// `max_tokens` ограничивает число vision-токенов сверху (даунскейл в
    /// препроцессинге). `None` — потолок из конфига модели (у Muse Glimmer 4096).
    pub fn encode_image(
        &self,
        path: &Path,
        max_tokens: Option<usize>,
    ) -> Result<MediaEmbedding, LlmError> {
        let guard = self
            .pipeline
            .lock()
            .map_err(|_| LlmError("pipeline mutex poisoned".into()))?;
        let (embeds, grid_hw) = match &*guard {
            LlmPipeline::MuseGlimmer(m) => (
                m.encode_image_limited(path, max_tokens)
                    .map_err(|e| LlmError(format!("image encode: {e}")))?,
                (0, 0),
            ),
            // MiniCPM-V 4.7: миниатюра и срезы, заполнитель с меткой номера.
            LlmPipeline::Hybrid(h) if h.is_minicpm() => {
                let (embeds, layout) = h
                    .encode_image_minicpm(path, max_tokens)
                    .map_err(|e| LlmError(format!("image encode: {e}")))?;
                let tokens = embeds.dims()[0];
                let block = h.minicpm_prompt_block(&layout).map_err(|e| LlmError(e.to_string()))?;
                let prompt_block = format!("{MINICPM_IMAGE_ID_MARK}{block}");
                return Ok(MediaEmbedding {
                    kind: MediaKind::Image,
                    embeds,
                    tokens,
                    prompt_block,
                    grid_hw: (0, 0),
                    blocks: 1,
                    layout: Some(layout),
                    audio: None,
                    deepstack: Vec::new(),
                });
            }
            // Модель целиком на карте (MoE 35B-A3B — 22 из 24 ГБ): башне на
            // крупной картинке может не хватить памяти под активации. Тогда —
            // та же картинка с вдвое меньшим числом токенов, пока не влезет:
            // текст остаётся на полной скорости, а не уходит в RAM ради зрения.
            LlmPipeline::Hybrid(h) => {
                let mut cap = max_tokens;
                let (embeds, grid_hw, deepstack) = loop {
                    match h.encode_image_deepstack(path, cap) {
                        Ok(v) => break v,
                        Err(e) if is_oom(&e.to_string()) => {
                            let used = h
                                .image_limits(cap)
                                .and_then(|l| h.image_token_count(path, l))
                                .map_err(|e| LlmError(format!("image encode: {e}")))?;
                            if used <= MIN_IMAGE_TOKENS_ON_OOM {
                                return Err(LlmError(format!("image encode: {e}")));
                            }
                            let next = (used / 2).max(MIN_IMAGE_TOKENS_ON_OOM);
                            eprintln!("[synaptix] картинка {used} токенов не влезла в VRAM — повтор с {next}");
                            if let Device::Cuda(o) = self.device {
                                let _ = synaptix_core::memory::cuda_pool::hard_trim_all_pools_device(o);
                            }
                            cap = Some(next);
                        }
                        Err(e) => return Err(LlmError(format!("image encode: {e}"))),
                    }
                };
                // Qwen3-VL: deepstack-отводы башни идут к первым блокам LLM.
                let tokens = embeds.dims()[0];
                let mut prompt_block = guard.image_block(tokens);
                prompt_block.push_str(h.media_separator());
                return Ok(MediaEmbedding { kind: MediaKind::Image, embeds, tokens, prompt_block, grid_hw, blocks: 1, layout: None, audio: None, deepstack });
            }
            LlmPipeline::Qwen4Exp(q) => {
                let limits = q
                    .image_limits(max_tokens)
                    .map_err(|e| LlmError(format!("image encode: {e}")))?;
                q.encode_image(path, limits)
                    .map_err(|e| LlmError(format!("image encode: {e}")))?
            }
            LlmPipeline::Gemma4(g) => (
                g.encode_image(path, max_tokens)
                    .map_err(|e| LlmError(format!("image encode: {e}")))?,
                (0, 0),
            ),
            LlmPipeline::Inkling2(p) => (
                p.encode_image(path, max_tokens)
                    .map_err(|e| LlmError(format!("image encode: {e}")))?,
                (0, 0),
            ),
            // Mistral 5: блок `[IMG]`/`[IMG_BREAK]`/`[IMG_END]` по сетке, признаки —
            // только на места `[IMG]`.
            LlmPipeline::Mistral5(p) => {
                let (embeds, (rows, cols)) = p
                    .encode_image(path, max_tokens)
                    .map_err(|e| LlmError(format!("image encode: {e}")))?;
                return Ok(MediaEmbedding {
                    kind: MediaKind::Image,
                    embeds,
                    tokens: rows * (cols + 1),
                    prompt_block: p.image_block(rows, cols),
                    grid_hw: (rows, cols),
                    blocks: 1,
                    layout: None,
                    audio: None,
                    deepstack: Vec::new(),
                });
            }
            // Hy4: сетка (строк, столбцов с newline) — для позиций M-RoPE.
            LlmPipeline::Hy4(p) => p
                .encode_image(path, max_tokens)
                .map_err(|e| LlmError(format!("image encode: {e}")))?,
            LlmPipeline::Ling32(p) => {
                let limits = p
                    .image_limits(max_tokens)
                    .map_err(|e| LlmError(format!("image encode: {e}")))?;
                p.encode_image(path, limits)
                    .map_err(|e| LlmError(format!("image encode: {e}")))?
            }
            _ => return Err(LlmError("архитектура не принимает картинки".into())),
        };
        let tokens = embeds.dims()[0];
        let mut prompt_block = guard.image_block(tokens);
        if let LlmPipeline::Hybrid(h) = &*guard {
            prompt_block.push_str(h.media_separator());
        }
        Ok(MediaEmbedding { kind: MediaKind::Image, embeds, tokens, prompt_block, grid_hw, blocks: 1, layout: None, audio: None, deepstack: Vec::new() })
    }

    pub fn encode_video(&self, path: &Path) -> Result<MediaEmbedding, LlmError> {
        self.encode_video_with(path, VideoEncodeOptions::default())
    }

    pub fn encode_video_opts(&self, path: &Path, with_audio: bool) -> Result<MediaEmbedding, LlmError> {
        self.encode_video_with(path, VideoEncodeOptions { with_audio, ..Default::default() })
    }

    pub fn encode_video_with(&self, path: &Path, opts: VideoEncodeOptions) -> Result<MediaEmbedding, LlmError> {
        let guard = self
            .pipeline
            .lock()
            .map_err(|_| LlmError("pipeline mutex poisoned".into()))?;
        let mut audio: Option<Tensor> = None;
        let (embeds, prompt_block, grid_hw, blocks) = match &*guard {
            LlmPipeline::MuseGlimmer(m) => {
                let (embeds, info) = m
                    .encode_video(path)
                    .map_err(|e| LlmError(format!("video encode: {e}")))?;
                (embeds, info.prompt_block(), (0, 0), info.groups)
            }
            LlmPipeline::Hybrid(h) => {
                let mut cap: Option<usize> = opts.max_total_tokens.filter(|v| *v > 0);
                let bundle = opts.with_audio.then_some(self.model_path.as_path());
                let (embeds, info) = loop {
                    match h.encode_video_with_config(path, opts.target_fps, opts.max_frames, cap, bundle) {
                        Ok((v, info, a)) => {
                            audio = a;
                            break (v, info);
                        }
                        Err(e) if is_oom(&e.to_string()) => {
                            let used = cap.unwrap_or_else(|| h.video_token_budget());
                            if used <= MIN_VIDEO_TOKENS_ON_OOM {
                                return Err(LlmError(format!("video encode: {e}")));
                            }
                            let next = (used / 2).max(MIN_VIDEO_TOKENS_ON_OOM);
                            eprintln!("[synaptix] видео {used} токенов не влезло в VRAM — повтор с {next}");
                            if let Device::Cuda(o) = self.device {
                                let _ = synaptix_core::memory::cuda_pool::hard_trim_all_pools_device(o);
                            }
                            cap = Some(next);
                        }
                        Err(e) => return Err(LlmError(format!("video encode: {e}"))),
                    }
                };
                (embeds, info.prompt_block() + h.media_separator(), info.grid_hw, info.groups)
            }
            LlmPipeline::Qwen4Exp(q) => {
                let mut cap: Option<usize> = opts.max_total_tokens.filter(|v| *v > 0);
                let (embeds, info) = loop {
                    match q.encode_video_with_config(path, opts.target_fps, opts.max_frames, cap) {
                        Ok(res) => break res,
                        Err(e) if is_oom(&e.to_string()) => {
                            let used = cap.unwrap_or(4096);
                            if used <= MIN_VIDEO_TOKENS_ON_OOM {
                                return Err(LlmError(format!("video encode: {e}")));
                            }
                            let next = (used / 2).max(MIN_VIDEO_TOKENS_ON_OOM);
                            eprintln!("[synaptix] видео {used} токенов не влезло в VRAM — повтор с {next}");
                            if let Device::Cuda(o) = self.device {
                                let _ = synaptix_core::memory::cuda_pool::hard_trim_all_pools_device(o);
                            }
                            cap = Some(next);
                        }
                        Err(e) => return Err(LlmError(format!("video encode: {e}"))),
                    }
                };
                (embeds, info.prompt_block(), info.grid_hw, info.groups)
            }
            LlmPipeline::Ling32(p) => {
                let (embeds, info) = p
                    .encode_video_with_info(path)
                    .map_err(|e| LlmError(format!("video encode: {e}")))?;
                (embeds, info.prompt_block(), info.grid_hw, info.groups)
            }
            _ => return Err(LlmError("архитектура не принимает видео".into())),
        };
        let tokens = embeds.dims()[0] + audio.as_ref().map_or(0, |a| a.dims()[0]);
        Ok(MediaEmbedding {
            kind: MediaKind::Video,
            embeds,
            tokens,
            prompt_block,
            grid_hw,
            blocks,
            layout: None,
            audio,
            deepstack: Vec::new(),
        })
    }
}

impl Llm {
    /// Умеет ли модель слушать звук (аудио-башня WeMM-Video в бандле).
    pub fn supports_audio(&self) -> bool {
        matches!(self.pipeline.lock().as_deref(), Ok(LlmPipeline::Hybrid(h)) if h.has_audio_tower(&self.model_path))
    }

    /// Модель принимает только звук, без текста (Qwen3-Omni Captioner):
    /// клиенты отбрасывают текст запроса — реплика пользователя состоит из
    /// одного аудиоблока, как у процессора оригинала.
    pub fn audio_only_prompt(&self) -> bool {
        matches!(self.pipeline.lock().as_deref(), Ok(LlmPipeline::Hybrid(h)) if h.config.audio_only)
    }

    /// Промпт после шаблона — поправки модели: Qwen3-Omni Captioner вызывают
    /// без `enable_thinking`, и пустого блока `<think>\n\n</think>\n\n`,
    /// который шаблон ставит при `false`, у оригинала нет (с ним модель
    /// сразу закрывала ответ).
    pub fn finalize_prompt(&self, prompt: String) -> String {
        if self.audio_only_prompt() {
            if let Some(p) = prompt.strip_suffix("<think>\n\n</think>\n\n") {
                return p.to_string();
            }
        }
        prompt
    }

    /// Медиаблок стоит вплотную к тексту, без перевода строки (шаблон Audio
    /// Flamingo Next: `<sound>` + вопрос) — клиентам, которые сами склеивают
    /// блок с текстом (служба).
    pub fn media_joins_text(&self) -> bool {
        matches!(self.pipeline.lock().as_deref(), Ok(LlmPipeline::Hybrid(h)) if h.config.af_next || h.config.omni)
    }

    /// Системная реплика, с которой модель обучалась, если её нужно ставить
    /// без явной (WeMM-Video — «You are a helpful assistant.»).
    pub fn default_system_prompt(&self) -> Option<&'static str> {
        match self.pipeline.lock().as_deref() {
            Ok(LlmPipeline::Hybrid(h)) => h.default_system_prompt(),
            _ => None,
        }
    }

    /// Кодирует звук аудио-башней (WeMM-Video): 16 кГц моно, Whisper +
    /// Q-Former, блок промпта с метками времени через 1 с.
    pub fn encode_audio(&self, path: &Path) -> Result<MediaEmbedding, LlmError> {
        let guard = self
            .pipeline
            .lock()
            .map_err(|_| LlmError("pipeline mutex poisoned".into()))?;
        let LlmPipeline::Hybrid(h) = &*guard else {
            return Err(LlmError("архитектура не принимает звук".into()));
        };
        let a = h
            .encode_audio(&self.model_path, path)
            .map_err(|e| LlmError(format!("audio encode: {e}")))?;
        let tokens = a.embeds.dims()[0];
        Ok(MediaEmbedding {
            kind: MediaKind::Audio,
            embeds: a.embeds,
            tokens,
            prompt_block: a.prompt_block + h.media_separator(),
            grid_hw: (0, 0),
            blocks: 1,
            layout: None,
            audio: None,
            deepstack: a.deepstack,
        })
    }
}

/// Обёртки блока картинки в промпте Muse Glimmer (см. `MediaEmbedding::prompt_block`).
const IMAGE_START_TOKEN: &str = "<|image_start|>";
const IMAGE_END_TOKEN: &str = "<|image_end|>";
/// Заполнитель одного vision-токена картинки — `config.image_token_id`.
const IMAGE_PAD_TOKEN: &str = "<|patch|>";
/// То же для Qwen-гибрида (Qwen3.5/3.6/3.8 — токены семейства Qwen-VL).
const QWEN_VISION_START_TOKEN: &str = "<|vision_start|>";
const QWEN_VISION_END_TOKEN: &str = "<|vision_end|>";
const QWEN_IMAGE_PAD_TOKEN: &str = "<|image_pad|>";
/// То же у Gemma-4: `boi`/`eoi` из tokenizer_config и заполнитель мягкого
/// токена (`image_token_id` = 258880).
const GEMMA4_IMAGE_START_TOKEN: &str = "<|image>";
const GEMMA4_IMAGE_END_TOKEN: &str = "<image|>";
const GEMMA4_IMAGE_PAD_TOKEN: &str = "<|image|>";

/// Разметка размышлений хода (см. [`LlmGeneration::set_thinking`]).
struct ThinkMarkup {
    /// Токен, открывающий размышления; `None` — ход начинается внутри них
    /// (шаблон открыл `<think>`).
    open: Option<u32>,
    /// Токен, закрывающий размышления.
    close: u32,
    /// Что вставить за модель, когда бюджет исчерпан.
    forced: &'static str,
}

pub struct LlmGeneration<'a> {
    model: &'a Llm,
    opts: GenerationOptions,
    stop_sequences: Vec<String>,
    stop_tokens: Vec<u32>,
    interrupt: Option<Box<dyn Fn() -> bool + 'a>>,
    constraint: Option<synaptix_llm_common::generate::SharedConstraint>,
    /// Ход начинается внутри размышлений; значение — их бюджет в токенах
    /// (0 — без предела). См. [`LlmGeneration::set_thinking`].
    thinking: Option<usize>,
    /// Сила подавления направления отказа на лету (`0.0` — выкл, `1.0` — вкл).
    uncensored: f32,
    finish: GenerationFinish,
}

/// Почему ход остановился.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FinishReason {
    /// Модель закончила сама (стоп-токен).
    #[default]
    Eos,
    /// Встретилась стоп-строка.
    Stop,
    /// Остановил вызывающий (его `on_token` вернул `false`).
    Callback,
    /// Упёрлись в предел: `max_new_tokens` или конец контекста. Ответ оборван.
    Length,
}

impl FinishReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Eos => "eos",
            Self::Stop => "stop",
            Self::Callback => "callback",
            Self::Length => "length",
        }
    }
}

/// Итог хода (см. [`LlmGeneration::finish`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct GenerationFinish {
    pub reason: FinishReason,
    /// Сгенерировано токенов (вместе с размышлениями и вставленным закрытием).
    pub tokens: usize,
    /// Из них — токены размышлений (если ход объявлен думающим).
    pub thinking_tokens: usize,
    /// Ход кончился ВНУТРИ размышлений: ответа нет. Вместе с `Length` это
    /// «размышления съели весь предел».
    pub thinking_open: bool,
    /// Размышления исчерпали бюджет и были закрыты принудительно.
    pub thinking_forced: bool,
}

impl<'a> LlmGeneration<'a> {
    pub fn new(model: &'a Llm, opts: GenerationOptions) -> Self {
        Self {
            model,
            opts,
            stop_sequences: Vec::new(),
            stop_tokens: Vec::new(),
            interrupt: None,
            constraint: None,
            thinking: None,
            uncensored: 0.0,
            finish: GenerationFinish::default(),
        }
    }

    /// Включить/выключить режим «без цензуры» на лету (`0.0` — выкл, `1.0` — вкл).
    pub fn set_uncensored(&mut self, alpha: f32) {
        self.uncensored = alpha.max(0.0);
    }

    /// Ход с размышлениями, бюджет — `budget` токенов; 0 — без предела,
    /// только учёт для [`Self::finish`]. Разметку задаёт архитектура: у
    /// ChatML-моделей ход начинается внутри `<think>` (его открыл шаблон) и
    /// закрывается `</think>`, у Inkling-2 размышления — часть реплики
    /// `<|content_thinking|>` … `<|end_message|>`.
    ///
    /// Размышления и ответ делят `max_new_tokens`, и мягкая просьба «думай
    /// кратко» в шаблоне модель не связывает: Qwen3.8 на трудной задаче тратил
    /// на размышления все 16К токенов хода и не доходил ни до ответа, ни до
    /// вызова инструмента. С бюджетом размышления, не закрытые к его концу,
    /// закрываются принудительно (`</think>`; у Inkling-2 — конец части и
    /// начало новой реплики), и остаток предела достаётся ответу. Действует у
    /// моделей, где маркеры — отдельные токены, в ходах через сессию без
    /// вложений.
    pub fn set_thinking(&mut self, budget: usize) {
        self.thinking = Some(budget);
    }

    /// Итог последнего хода: причина остановки и судьба размышлений.
    pub fn finish(&self) -> GenerationFinish {
        self.finish
    }

    /// Вывод строго по грамматике (см. [`super::super::llm::json_constraint`]).
    pub fn set_constraint(&mut self, m: synaptix_infer::structured::GrammarMatcher) {
        self.constraint = Some(synaptix_llm_common::generate::SharedConstraint::new(m));
    }

    /// Флаг прерывания, который движок опрашивает между чанками префилла
    /// (до первого токена `on_token` не зовётся, и Stop иначе ждал конца
    /// префилла). Прерванный префилл — ошибка с текстом
    /// [`synaptix_llm_common::INTERRUPTED`].
    pub fn set_interrupt(&mut self, interrupted: impl Fn() -> bool + 'a) {
        self.interrupt = Some(Box::new(interrupted));
    }

    pub fn add_stop_sequence(&mut self, seq: &str) {
        if !seq.is_empty() {
            self.stop_sequences.push(seq.to_string());
        }
    }

    pub fn set_stop_tokens(&mut self, tokens: Vec<u32>) {
        self.stop_tokens = tokens;
    }

    pub fn generate_streaming<F>(
        &mut self,
        prompt_ids: &[u32],
        tokenizer: &LlmTokenizer,
        on_token: F,
    ) -> Result<(), LlmError>
    where
        F: FnMut(u32, &str) -> bool,
    {
        let kv_tokens = self.opts.max_seq_len.max(1).min(prompt_ids.len() + self.opts.max_new_tokens + 1);
        // Разовый ход — тем же путём, что ходы службы и чата: через временную
        // сессию префикс-KV. Иначе длинный промпт на карте, занятой весами,
        // шёл без возврата блоков на декод (стрим с хоста на каждом токене) и
        // без повтора после нехватки памяти (`synaptix run` на 83К падал с OOM).
        // `SYN_NO_TEMP_SESSION=1` — прежний прямой путь.
        if std::env::var_os("SYN_NO_TEMP_SESSION").is_none() {
            let mut on_token = on_token;
            let mut retries = 0;
            loop {
                let mut emitted = false;
                let r = match self.model.new_kv_session(kv_tokens, self.opts.max_new_tokens) {
                    Ok(None) => break,
                    Ok(Some(mut session)) => self
                        .generate_streaming_cached(&mut session, prompt_ids, tokenizer, |id, s| {
                            emitted = true;
                            on_token(id, s)
                        })
                        .map(|_| ()),
                    Err(e) => Err(e),
                };
                let Err(e) = r else { return Ok(()) };
                let msg = e.to_string().to_ascii_lowercase();
                let oom = msg.contains("out of memory") || msg.contains("oom") || msg.contains("alloc_");
                if emitted || !oom || retries >= 8 || !self.model.shed_blocks() {
                    return Err(e);
                }
                retries += 1;
            }
            return self.generate_streaming_direct(prompt_ids, tokenizer, on_token);
        }
        self.generate_streaming_direct(prompt_ids, tokenizer, on_token)
    }

    fn generate_streaming_direct<F>(
        &mut self,
        prompt_ids: &[u32],
        tokenizer: &LlmTokenizer,
        on_token: F,
    ) -> Result<(), LlmError>
    where
        F: FnMut(u32, &str) -> bool,
    {
        let _runtime = self.model.runtime_scope();
        let _ablit = if self.uncensored > 0.0 {
            let dirs = self.model.ensure_ablit(tokenizer);
            Some(synaptix_llm_common::ablit::enter(dirs.as_ref(), self.uncensored))
        } else {
            None
        };
        let kv_tokens = self.opts.max_seq_len.max(1).min(prompt_ids.len() + self.opts.max_new_tokens + 1);
        self.model.fit_vram(self.model.kv_session_bytes(kv_tokens), prompt_ids.len());
        let cfg = GenerationConfig { constraint: self.constraint.clone(), uncensored: self.uncensored,
            max_new_tokens: self.opts.max_new_tokens,
            temperature: self.opts.temperature,
            top_k: self.opts.top_k,
            top_p: self.opts.top_p,
            min_p: self.opts.min_p,
            repetition_penalty: self.opts.repeat_penalty,
            repeat_last_n: self.opts.repeat_last_n,
            presence_penalty: self.opts.presence_penalty,
            frequency_penalty: self.opts.frequency_penalty,
            seed: self.opts.seed,
            eos_token_id: None,
            eos_token_ids: self.stop_tokens.clone(),
            max_seq: Some(self.opts.max_seq_len.max(1)),
            prefill_batch: prefill_chunk_size(),
        };

        let mut sink = DeltaSink {
            tokenizer,
            on_token,
            acc: Vec::new(),
            inc: IncrementalDecode::default(),
            decoded: String::new(),
            stop_sequences: &self.stop_sequences,
            interrupt: self.interrupt.as_deref(),
        };

        let pipeline = self
            .model
            .pipeline
            .lock()
            .map_err(|_| LlmError("pipeline mutex poisoned".into()))?;
        pipeline.generate_streaming(prompt_ids, cfg, &mut sink)
    }
}

impl<'a> LlmGeneration<'a> {
    /// Как [`Self::generate_streaming`], но с префикс-KV: всё, что уже лежит в
    /// `session`, не считается заново. Возвращает, сколько токенов промпта
    /// удалось переиспользовать.
    ///
    /// Сессия обновляется на КОНЕЦ ПРОМПТА этого хода — следующий ход,
    /// дописавший в историю ответ модели и результаты инструментов, продолжит с
    /// этой точки. Расхождение промпта с кэшем (сжали историю, отредактировали
    /// сообщение, сменили системный prompt) обнаруживается сравнением токенов и
    /// просто приводит к полному префиллу.
    pub fn generate_streaming_cached<F>(
        &mut self,
        session: &mut LlmKvSession,
        prompt_ids: &[u32],
        tokenizer: &LlmTokenizer,
        mut on_token: F,
    ) -> Result<usize, LlmError>
    where
        F: FnMut(u32, &str) -> bool,
    {
        self.finish = GenerationFinish::default();
        let _ablit = if self.uncensored > 0.0 {
            let dirs = self.model.ensure_ablit(tokenizer);
            Some(synaptix_llm_common::ablit::enter(dirs.as_ref(), self.uncensored))
        } else {
            None
        };
        let max_new = self.opts.max_new_tokens;
        let single = |s: &str| match tokenizer.encode(s) {
            Ok(ids) if ids.len() == 1 => Some(ids[0]),
            _ => None,
        };
        // Разметка размышлений задаётся архитектурой: у ChatML-моделей ход
        // начинается внутри `<think>` и кончается на `</think>`; у Inkling-2
        // размышления — отдельная часть реплики `<|content_thinking|>` …
        // `<|end_message|>`, которую модель открывает сама (или не открывает).
        let markup = match self.thinking {
            None => None,
            Some(_) if self.model.thinking_in_parts() => {
                use crate::facade::chat::inkling::markup as ink;
                match (single(ink::THINKING), single(ink::END)) {
                    (Some(open), Some(close)) => {
                        Some(ThinkMarkup { open: Some(open), close, forced: ink::FORCED_THINKING_CLOSE })
                    }
                    _ => None,
                }
            }
            Some(_) => {
                let tags = crate::facade::chat::think_tags(tokenizer);
                single(tags.close)
                    // Шаблон мог сам закрыть блок размышлений (`<think>\n\n</think>`):
                    // режим без размышлений, выбранный в чате меткой (`{REASON:ilow}` у
                    // моделей DavidAU), хотя ход просили с размышлениями. Тогда ждать
                    // `</think>` от модели нечего.
                    .filter(|&c| {
                        let last = |t: u32| prompt_ids.iter().rposition(|&x| x == t);
                        let open = single(tags.open).and_then(last);
                        !matches!((open, last(c)), (Some(o), Some(cl)) if cl > o)
                    })
                    .map(|close| ThinkMarkup { open: None, close, forced: tags.forced })
            }
        };
        let budget = match (&markup, self.thinking) {
            (Some(_), Some(b)) if b > 0 && b < max_new => b,
            _ => 0,
        };
        let (open, close) = match &markup {
            Some(m) => (m.open, Some(m.close)),
            None => (None, None),
        };
        let resume = session.resume_at();
        // Учёт хода: токены, размышления, кто остановил.
        struct Track {
            n: usize,
            last: Option<u32>,
            callback_stop: bool,
            /// Сейчас внутри размышлений.
            inside: bool,
            /// Токенов размышлений (без открывающей и закрывающей разметки).
            think: usize,
            /// Токены первого прохода — для пересчёта после закрытия по бюджету.
            seq: Vec<u32>,
            over: bool,
            tail: String,
        }
        let mut tr = Track {
            n: 0,
            last: None,
            callback_stop: false,
            inside: markup.as_ref().is_some_and(|m| m.open.is_none()),
            think: 0,
            seq: Vec::new(),
            over: false,
            tail: String::new(),
        };
        let stop_len = self.stop_sequences.iter().map(|s| s.len()).max().unwrap_or(0);
        let mut feed = |tr: &mut Track, id: u32, s: &str, budget: usize, on_token: &mut F| -> bool {
            tr.n += 1;
            tr.last = Some(id);
            if budget > 0 {
                tr.seq.push(id);
            }
            if tr.inside {
                if Some(id) == close {
                    tr.inside = false;
                } else {
                    tr.think += 1;
                }
            } else if open.is_some() && Some(id) == open {
                tr.inside = true;
            }
            if stop_len > 0 {
                tr.tail.push_str(s);
                if tr.tail.len() > 4 * stop_len + 64 {
                    let cut = tr.tail.floor_char_boundary(tr.tail.len() - (2 * stop_len + 32));
                    tr.tail.drain(..cut);
                }
            }
            if !on_token(id, s) {
                tr.callback_stop = true;
                return false;
            }
            if budget > 0 && tr.inside && tr.think >= budget {
                tr.over = true;
                return false;
            }
            true
        };
        let reused = self.generate_streaming_cached_split(session, prompt_ids, tokenizer, |id, s| {
            feed(&mut tr, id, s, budget, &mut on_token)
        })?;
        let mut total_prompt = prompt_ids.len();
        if tr.over && !tr.callback_stop {
            // Бюджет размышлений исчерпан: закрываем их за модель и даём ей
            // остаток предела на ответ. Вставка уходит вызывающему как обычные
            // токены — его разбор размышлений увидит закрытие. Размышления
            // пересчитываются префиллом от точки возврата (конец промпта) —
            // секунда-две на несколько тысяч токенов.
            let forced = markup.as_ref().map_or("", |m| m.forced);
            let forced = tokenizer.encode(forced).map_err(|e| LlmError(e.to_string()))?;
            let mut prompt2 = Vec::with_capacity(prompt_ids.len() + tr.seq.len() + forced.len());
            prompt2.extend_from_slice(prompt_ids);
            prompt2.extend_from_slice(&tr.seq);
            let mut go = true;
            for id in &forced {
                prompt2.push(*id);
                if go {
                    let piece = tokenizer.decode(&[*id]).unwrap_or_default();
                    go = feed(&mut tr, *id, &piece, 0, &mut on_token);
                }
            }
            tr.inside = false;
            self.finish.thinking_forced = true;
            if go {
                self.opts.max_new_tokens = max_new.saturating_sub(tr.n).max(1);
                // Точка возврата сессии — не дальше конца исходного промпта:
                // следующий ход истории размышлений не несёт.
                session.set_resume_at(Some(resume.unwrap_or(prompt_ids.len()).min(prompt_ids.len())));
                total_prompt = prompt2.len() - tr.n;
                let r = self.generate_streaming_cached_split(session, &prompt2, tokenizer, |id, s| {
                    feed(&mut tr, id, s, 0, &mut on_token)
                });
                self.opts.max_new_tokens = max_new;
                r?;
            }
        }
        let stopped_by_sequence = !self.stop_sequences.is_empty()
            && self.stop_sequences.iter().any(|s| tr.tail.contains(s.as_str()));
        self.finish.tokens = tr.n;
        self.finish.thinking_tokens = tr.think;
        self.finish.thinking_open = tr.inside;
        self.finish.reason = if tr.callback_stop {
            FinishReason::Callback
        } else if tr.last.is_some_and(|t| self.stop_tokens.contains(&t)) {
            FinishReason::Eos
        } else if stopped_by_sequence {
            FinishReason::Stop
        } else if tr.n >= max_new || total_prompt + tr.n + 3 >= session.ctx_tokens {
            FinishReason::Length
        } else {
            FinishReason::Eos
        };
        Ok(reused)
    }

    /// Ход через сессию с возвратом блоков после длинного префилла.
    fn generate_streaming_cached_split<F>(
        &mut self,
        session: &mut LlmKvSession,
        prompt_ids: &[u32],
        tokenizer: &LlmTokenizer,
        on_token: F,
    ) -> Result<usize, LlmError>
    where
        F: FnMut(u32, &str) -> bool,
    {
        // Длинному префиллу план мог отдать хосту блоки только под активации
        // куска. Тогда префилл — отдельным проходом (первый токен никому не
        // уходит), и второй проход, найдя промпт в кэше сессии (пересчёт —
        // хвост до 63 токенов), планирует без активаций и возвращает блоки:
        // иначе весь ответ этого хода стримил бы их с хоста на каждом токене.
        let parked = if session.is_parked() { self.model.kv_session_bytes(session.ctx_tokens) } else { 0 };
        let fresh = prompt_ids.len().saturating_sub(session.reusable(prompt_ids));
        {
            let _runtime = self.model.runtime_scope();
            self.model.fit_vram(parked, fresh);
        }
        let split = fresh > 256
            && self.opts.max_new_tokens > 1
            && self.model.regrow_after_prefill.swap(false, std::sync::atomic::Ordering::Relaxed);
        if split {
            let resume = session.resume_at();
            let max_new = self.opts.max_new_tokens;
            self.opts.max_new_tokens = 1;
            let r = self.generate_streaming_cached_pass(session, prompt_ids, tokenizer, |_, _| false);
            self.opts.max_new_tokens = max_new;
            session.set_resume_at(resume);
            let reused = r?;
            self.generate_streaming_cached_pass(session, prompt_ids, tokenizer, on_token)?;
            return Ok(reused);
        }
        self.generate_streaming_cached_pass(session, prompt_ids, tokenizer, on_token)
    }

    fn generate_streaming_cached_pass<F>(
        &mut self,
        session: &mut LlmKvSession,
        prompt_ids: &[u32],
        tokenizer: &LlmTokenizer,
        on_token: F,
    ) -> Result<usize, LlmError>
    where
        F: FnMut(u32, &str) -> bool,
    {
        let _runtime = self.model.runtime_scope();
        // Сессию могли припарковать в host-RAM на время вложенной генерации
        // (см. [`LlmKvSession::park_to_host`]). Забирать её обратно —
        // обязанность вызывающего, но забыть это дешевле, чем поймать
        // device mismatch посреди forward'а.
        self.model.sync_session_lora(session);
        let parked = if session.is_parked() { self.model.kv_session_bytes(session.ctx_tokens) } else { 0 };
        let fresh = prompt_ids.len().saturating_sub(session.reusable(prompt_ids));
        self.model.fit_vram(parked, fresh);
        if session.is_parked() {
            session.unpark_to(self.model.device)?;
        }
        let pipeline = self
            .model
            .pipeline
            .lock()
            .map_err(|_| LlmError("pipeline mutex poisoned".into()))?;
        let cfg = GenerationConfig { constraint: self.constraint.clone(), uncensored: self.uncensored,
            max_new_tokens: self.opts.max_new_tokens,
            temperature: self.opts.temperature,
            top_k: self.opts.top_k,
            top_p: self.opts.top_p,
            min_p: self.opts.min_p,
            repetition_penalty: self.opts.repeat_penalty,
            repeat_last_n: self.opts.repeat_last_n,
            presence_penalty: self.opts.presence_penalty,
            frequency_penalty: self.opts.frequency_penalty,
            seed: self.opts.seed,
            eos_token_id: None,
            eos_token_ids: self.stop_tokens.clone(),
            max_seq: Some(session.ctx_tokens),
            prefill_batch: prefill_chunk_size(),
        };
        let mut sink = DeltaSink {
            tokenizer,
            on_token,
            acc: Vec::new(),
            inc: IncrementalDecode::default(),
            decoded: String::new(),
            stop_sequences: &self.stop_sequences,
            interrupt: self.interrupt.as_deref(),
        };

        match &*pipeline {
            LlmPipeline::Hybrid(p) => {
                let SessionKind::Hybrid { mtp_kv, .. } = &session.kind else {
                    return Err(LlmError("префикс-KV: сессия от другой модели".into()));
                };
                // Сравнивать префиксы нужно в том виде, в каком промпт видит движок.
                let ids = p.maybe_prepend_bos(prompt_ids);
                // Граница — в токенах промпта без BOS.
                let resume_at = session.resume_at.take().map(|n| n + ids.len() - prompt_ids.len());
                // Сессия без кэша MTP-головы — ход без спекуляции: тот же
                // путь, что у медиа-хода, только без вложений.
                // Под грамматикой — тоже без спекуляции (черновые токены мимо маски).
                if !(mtp_enabled() && p.has_mtp()) || mtp_kv.layers.is_empty() || cfg.constraint.is_some() {
                    let reuse = if session.media.is_empty() { session.reusable(&ids) } else { 0 };
                    if reuse > 0 {
                        session.kv.seq_len = reuse;
                        let SessionKind::Hybrid { snap, .. } = &session.kind else {
                            unreachable!("проверено выше")
                        };
                        if let Some(sn) = snap.as_ref() {
                            session
                                .kv
                                .restore_linear(sn)
                                .map_err(|e| LlmError(e.to_string()))?;
                        }
                    } else {
                        session.reset_for_full();
                    }
                    let LlmKvSession { kv, ids: sess_ids, kind, .. } = session;
                    let SessionKind::Hybrid { snap, mtp_synced, .. } = kind else {
                        unreachable!("проверено выше")
                    };
                    *mtp_synced = false;
                    let mut new_snap: Option<Vec<LinearSnapshot>> = None;
                    let mut new_len = 0usize;
                    let res = p.generate_with_media_resume(
                        kv,
                        &ids,
                        &[],
                        cfg,
                        &mut sink,
                        resume_at,
                        Some(&mut |at: usize, kv_at: &LlmKvCache| {
                            new_snap = Some(kv_at.snapshot_linear_full()?);
                            new_len = at;
                            Ok(())
                        }),
                    );
                    // Граница — ровно на взятой из кэша точке (голова роли
                    // или чата, посчитан только хвост): точка остаётся там,
                    // иначе следующий ход с той же головой и другим хвостом
                    // ушёл бы в полный префилл.
                    if let Some(sn) = new_snap.filter(|_| !(reuse > 0 && resume_at == Some(reuse))) {
                        *snap = Some(sn);
                        *sess_ids = ids[..new_len].to_vec();
                    }
                    return match res {
                        Ok(_) => Ok(reuse),
                        Err(e) => Err(LlmError(e.to_string())),
                    };
                }
                // Префикс с медиа-строками текстовому промпту не принадлежит,
                // а после медиа-хода кэш MTP-головы отстал от основного —
                // в обоих случаях честный полный префилл.
                let mtp_synced = matches!(session.kind, SessionKind::Hybrid { mtp_synced: true, .. });
                let reuse = if session.media.is_empty() && mtp_synced {
                    session.reusable(&ids)
                } else {
                    0
                };
                if reuse > 0 {
                    session.kv.seq_len = reuse;
                    let SessionKind::Hybrid { mtp_kv, snap, mtp_len, .. } = &mut session.kind else {
                        unreachable!("проверено выше")
                    };
                    if let Some(sn) = snap.as_ref() {
                        session
                            .kv
                            .restore_linear(sn)
                            .map_err(|e| LlmError(e.to_string()))?;
                    }
                    mtp_kv.seq_len = *mtp_len;
                } else {
                    // Полный префилл: GDN-состояние обязано быть нулевым, иначе
                    // ход продолжит чужую рекуррентность.
                    session.reset_for_full();
                }

                let LlmKvSession { kv, ids: sess_ids, kind, .. } = session;
                let SessionKind::Hybrid { mtp_kv, snap, mtp_len, mtp_synced } = kind else {
                    unreachable!("проверено выше")
                };
                // Полный префилл через MTP-путь снова выравнивает обе головы.
                *mtp_synced = true;
                let mut new_snap: Option<Vec<LinearSnapshot>> = None;
                let mut new_mtp_len = 0usize;
                let mut new_len = 0usize;
                let res = p.generate_mtp_resume(
                    kv,
                    mtp_kv,
                    &ids,
                    cfg,
                    &mut sink,
                    resume_at,
                    &mut |at: usize, kv_at: &LlmKvCache, mtp_at: &LlmKvCache| {
                        new_snap = Some(kv_at.snapshot_linear_full()?);
                        new_mtp_len = mtp_at.seq_len;
                        new_len = at;
                        Ok(())
                    },
                );
                // Точку возврата обновляем, только если движок её действительно
                // снял (он ставит её на границу, кратную чанку GDN-скана, —
                // короткий промпт такой границы может не иметь). Иначе прежняя
                // остаётся в силе: она по-прежнему префикс этого промпта. Это
                // верно и при ошибке генерации — хвост за точкой всё равно
                // перезапишется следующим ходом.
                // Граница на взятой из кэша точке — точка остаётся (см. выше).
                if let Some(sn) = new_snap.filter(|_| !(reuse > 0 && resume_at == Some(reuse))) {
                    *snap = Some(sn);
                    *mtp_len = new_mtp_len;
                    *sess_ids = ids[..new_len].to_vec();
                }
                match res {
                    Ok(_) => Ok(reuse),
                    Err(e) => Err(LlmError(e.to_string())),
                }
            }
            LlmPipeline::MuseGlimmer(p) => {
                if !matches!(session.kind, SessionKind::Muse { .. }) {
                    return Err(LlmError("префикс-KV: сессия от другой модели".into()));
                }
                let ids = p.maybe_prepend_bos(prompt_ids);
                // Префикс с медиа-строками текстовому промпту не принадлежит.
                let mut reuse = if session.media.is_empty() {
                    session.reusable(&ids)
                } else {
                    0
                };
                // Путь декода выбирается так же, как в `generate_streaming`.
                let dflash_path =
                    cfg.constraint.is_none() && dflash_enabled() && p.has_dflash();
                let SessionKind::Muse { dcache } = &mut session.kind else {
                    unreachable!("проверено выше")
                };
                if reuse > 0 && dflash_path {
                    // Контекст драфтера — роллинг-окно: если граница из него
                    // уже вышла, набирать его заново нечем (tap-hidden'ы
                    // префикса не хранятся), поэтому честно префиллим всё.
                    let ok = dcache
                        .as_mut()
                        .map(|d| d.truncate_to(reuse))
                        .unwrap_or(false);
                    if !ok {
                        reuse = 0;
                    }
                }
                if reuse > 0 {
                    session.kv.seq_len = reuse;
                } else {
                    session.reset_for_full();
                }
                let LlmKvSession { kv, ids: sess_ids, kind, .. } = session;
                let SessionKind::Muse { dcache } = kind else {
                    unreachable!("проверено выше")
                };
                // Порядок ровно как в `LlmPipeline::generate_streaming`: иначе
                // ход с кэшем и ход без кэша разрешали бы greedy-ничьи разными
                // путями (спекулятивный против обычного) и расходились в тексте.
                let res = if dflash_path {
                    let d = dcache
                        .as_mut()
                        .ok_or_else(|| LlmError("префикс-KV: сессия без кэша DFlash".into()))?;
                    p.generate_dflash_resume(kv, d, &ids, cfg, &mut sink)
                        .map(|_| ())
                } else if cfg.temperature == 0.0
                    && matches!(p.model.device, synaptix_core::device::Device::Cuda(_))
                {
                    p.generate_lookup_resume(kv, &ids, cfg, &mut sink).map(|_| ())
                } else if graph_decode_enabled() && p.graph_decode_supported() {
                    p.generate_with_graph_resume(kv, &ids, cfg, &mut sink).map(|_| ())
                } else {
                    p.generate_streaming_resume(kv, &ids, cfg, &mut sink).map(|_| ())
                };
                // У Muse точка возврата — весь промпт: linear-слоёв нет, а
                // attention-кэш усекается по `seq_len` (в пределах ring-окна).
                // Точка возврата — только после успешного хода: при ошибке посреди
                // префилла KV дописан не до конца, и следующий ход, решив, что
                // промпт в кэше, читал бы недописанные строки.
                *sess_ids = if res.is_ok() { kv_ids(&ids, &sink.acc, kv.seq_len) } else { Vec::new() };
                session.media.clear();
                match res {
                    Ok(()) => Ok(reuse),
                    Err(e) => Err(LlmError(e.to_string())),
                }
            }
            LlmPipeline::Gemma4(p) => {
                if !matches!(session.kind, SessionKind::Plain) {
                    return Err(LlmError("префикс-KV: сессия от другой модели".into()));
                }
                // Префикс с медиа-строками текстовому промпту не принадлежит.
                let reuse = if session.media.is_empty() {
                    session.reusable(prompt_ids)
                } else {
                    0
                };
                if reuse > 0 {
                    session.kv.seq_len = reuse;
                } else {
                    session.reset_for_full();
                }
                let res = if graph_decode_enabled() && p.graph_decode_supported() {
                    p.generate_with_graph_resume(&mut session.kv, prompt_ids, cfg, &mut sink)
                        .map(|_| ())
                } else {
                    p.generate_streaming_resume(&mut session.kv, prompt_ids, cfg, &mut sink)
                        .map(|_| ())
                };
                // Точка возврата — только после успешного хода: при ошибке посреди
                // префилла KV дописан не до конца, и следующий ход, решив, что
                // промпт в кэше, читал бы недописанные строки.
                session.ids = if res.is_ok() { kv_ids(prompt_ids, &sink.acc, session.kv.seq_len) } else { Vec::new() };
                session.media.clear();
                match res {
                    Ok(()) => Ok(reuse),
                    Err(e) => Err(LlmError(e.to_string())),
                }
            }
            LlmPipeline::Qwen4Exp(p) => {
                let SessionKind::Qwen4Exp(s) = &mut session.kind else {
                    return Err(LlmError("префикс-KV: сессия от другой модели".into()));
                };
                let (_, _, reuse) = p
                    .generate_cached_streaming(s, prompt_ids, cfg, &mut sink)
                    .map_err(|e| LlmError(e.to_string()))?;
                Ok(reuse)
            }
            LlmPipeline::Inkling2(p) => {
                let SessionKind::Inkling2(s) = &mut session.kind else {
                    return Err(LlmError("префикс-KV: сессия от другой модели".into()));
                };
                let (_, _, reuse) = p
                    .generate_cached_streaming(s, prompt_ids, &cfg, &mut sink)
                    .map_err(|e| LlmError(e.to_string()))?;
                Ok(reuse)
            }
            LlmPipeline::Hy4(p) => {
                let SessionKind::Hy4(s) = &mut session.kind else {
                    return Err(LlmError("префикс-KV: сессия от другой модели".into()));
                };
                let (_, _, reuse) = p
                    .generate_cached_streaming(s, prompt_ids, &cfg, &mut sink)
                    .map_err(|e| LlmError(e.to_string()))?;
                Ok(reuse)
            }
            LlmPipeline::GptOss(p) => {
                let SessionKind::GptOss(s) = &mut session.kind else {
                    return Err(LlmError("префикс-KV: сессия от другой модели".into()));
                };
                let (_, _, reuse) = p
                    .generate_cached_streaming(s, prompt_ids, &cfg, &mut sink)
                    .map_err(|e| LlmError(e.to_string()))?;
                Ok(reuse)
            }
            LlmPipeline::Mistral5(p) => {
                let SessionKind::Mistral5(s) = &mut session.kind else {
                    return Err(LlmError("префикс-KV: сессия от другой модели".into()));
                };
                let (_, _, reuse) = p
                    .generate_cached_streaming(s, prompt_ids, &cfg, &mut sink)
                    .map_err(|e| LlmError(e.to_string()))?;
                Ok(reuse)
            }
            LlmPipeline::Ling32(p) => {
                let SessionKind::Ling32(s) = &mut session.kind else {
                    return Err(LlmError("префикс-KV: сессия от другой модели".into()));
                };
                let (_, _, reuse) = p
                    .generate_cached_streaming(s, prompt_ids, &cfg, &mut sink)
                    .map_err(|e| LlmError(e.to_string()))?;
                Ok(reuse)
            }
            // Плотные декодеры: точка возврата — весь промпт, кэш усекается
            // по `seq_len`. Медиа у них нет, так что `session.media` пуст.
            LlmPipeline::Qwen3(p) => {
                if !matches!(session.kind, SessionKind::Plain) {
                    return Err(LlmError("префикс-KV: сессия от другой модели".into()));
                }
                let reuse = session.reusable(prompt_ids);
                if reuse > 0 {
                    session.kv.seq_len = reuse;
                } else {
                    session.reset_for_full();
                }
                // Путь декода — как в `generate_streaming`: граф, если можно.
                let res = if graph_decode_enabled() && p.graph_decode_supported() {
                    p.generate_with_graph_resume(&mut session.kv, prompt_ids, cfg, &mut sink)
                } else {
                    p.generate_streaming_resume(&mut session.kv, prompt_ids, cfg, &mut sink)
                }
                .map(|_| ());
                // Точка возврата — только после успешного хода: при ошибке посреди
                // префилла KV дописан не до конца, и следующий ход, решив, что
                // промпт в кэше, читал бы недописанные строки.
                session.ids = if res.is_ok() { kv_ids(prompt_ids, &sink.acc, session.kv.seq_len) } else { Vec::new() };
                match res {
                    Ok(()) => Ok(reuse),
                    Err(e) => Err(LlmError(e.to_string())),
                }
            }
            LlmPipeline::Lfm3(p) => {
                if !matches!(session.kind, SessionKind::Plain) {
                    return Err(LlmError("префикс-KV: сессия от другой модели".into()));
                }
                // Состояние коротких свёрток не откатывается: кэш годен, только если новый
                // промпт продолжает его целиком; иначе — с нуля.
                let reuse = session.reusable(prompt_ids);
                let reuse = if reuse > 0 && reuse == session.kv.seq_len { reuse } else { 0 };
                if reuse == 0 {
                    session.reset_for_full();
                }
                let res = p.generate_streaming_resume(&mut session.kv, prompt_ids, cfg, &mut sink).map(|_| ());
                session.ids = if res.is_ok() { kv_ids(prompt_ids, &sink.acc, session.kv.seq_len) } else { Vec::new() };
                match res {
                    Ok(()) => Ok(reuse),
                    Err(e) => Err(LlmError(e.to_string())),
                }
            }
            LlmPipeline::Llama(p) => {
                if !matches!(session.kind, SessionKind::Plain) {
                    return Err(LlmError("префикс-KV: сессия от другой модели".into()));
                }
                let reuse = session.reusable(prompt_ids);
                if reuse > 0 {
                    session.kv.seq_len = reuse;
                } else {
                    session.reset_for_full();
                }
                let res = if graph_decode_enabled() && p.graph_decode_supported() {
                    p.generate_with_graph_resume(&mut session.kv, prompt_ids, cfg, &mut sink)
                } else {
                    p.generate_streaming_resume(&mut session.kv, prompt_ids, cfg, &mut sink)
                }
                .map(|_| ());
                // Точка возврата — только после успешного хода: при ошибке посреди
                // префилла KV дописан не до конца, и следующий ход, решив, что
                // промпт в кэше, читал бы недописанные строки.
                session.ids = if res.is_ok() { kv_ids(prompt_ids, &sink.acc, session.kv.seq_len) } else { Vec::new() };
                match res {
                    Ok(()) => Ok(reuse),
                    Err(e) => Err(LlmError(e.to_string())),
                }
            }
            LlmPipeline::Gemma3(p) => {
                if !matches!(session.kind, SessionKind::Plain) {
                    return Err(LlmError("префикс-KV: сессия от другой модели".into()));
                }
                // Сравнивать префиксы нужно в том виде, в каком промпт видит
                // движок: Gemma ставит BOS в начало.
                let ids = p.maybe_prepend_bos(prompt_ids);
                let reuse = session.reusable(&ids);
                if reuse > 0 {
                    session.kv.seq_len = reuse;
                } else {
                    session.reset_for_full();
                }
                let res = if graph_decode_enabled() && p.graph_decode_supported() {
                    p.generate_with_graph_resume(&mut session.kv, &ids, cfg, &mut sink)
                } else {
                    p.generate_streaming_resume(&mut session.kv, &ids, cfg, &mut sink)
                }
                .map(|_| ());
                // Точка возврата — только после успешного хода: при ошибке посреди
                // префилла KV дописан не до конца, и следующий ход, решив, что
                // промпт в кэше, читал бы недописанные строки.
                session.ids = if res.is_ok() { kv_ids(&ids, &sink.acc, session.kv.seq_len) } else { Vec::new() };
                match res {
                    Ok(()) => Ok(reuse),
                    Err(e) => Err(LlmError(e.to_string())),
                }
            }
        }
    }

    /// Префикс-KV для промпта с медиа-вложениями: как
    /// [`Self::generate_streaming_cached`], но строки вложений идут в
    /// кэш вместе с остальным префиксом. Подмена картинки при той же
    /// разметке ловится отпечатком строк (см. [`MediaSig`]). Поддержано у
    /// всех архитектур с сессией и башней (см. [`Llm::kv_session_media_ok`]);
    /// для прочих — ошибка, вызывающий идёт [`Self::generate_streaming_media`].
    pub fn generate_streaming_cached_media<F>(
        &mut self,
        session: &mut LlmKvSession,
        prompt_ids: &[u32],
        tokenizer: &LlmTokenizer,
        media: &[&MediaEmbedding],
        mut on_token: F,
    ) -> Result<usize, LlmError>
    where
        F: FnMut(u32, &str) -> bool,
    {
        // Точка возврата исходного промпта: после закрытия размышлений по
        // бюджету следующий ход истории размышлений не несёт.
        let resume = session.resume_at();
        let _ablit = if self.uncensored > 0.0 {
            let dirs = self.model.ensure_ablit(tokenizer);
            Some(synaptix_llm_common::ablit::enter(dirs.as_ref(), self.uncensored))
        } else {
            None
        };
        let len = prompt_ids.len();
        let first = self.with_think_budget(prompt_ids, tokenizer, &mut on_token, |g, ids, second, f| {
            if second {
                session.set_resume_at(Some(resume.unwrap_or(len).min(len)));
            }
            g.generate_streaming_cached_media_raw(session, ids, tokenizer, media, f)
        });
        first
    }

    fn generate_streaming_cached_media_raw<F>(
        &mut self,
        session: &mut LlmKvSession,
        prompt_ids: &[u32],
        tokenizer: &LlmTokenizer,
        media: &[&MediaEmbedding],
        on_token: F,
    ) -> Result<usize, LlmError>
    where
        F: FnMut(u32, &str) -> bool,
    {
        let _runtime = self.model.runtime_scope();
        self.model.sync_session_lora(session);
        let parked = if session.is_parked() { self.model.kv_session_bytes(session.ctx_tokens) } else { 0 };
        let fresh = prompt_ids.len().saturating_sub(session.reusable(prompt_ids));
        self.model.fit_vram(parked, fresh);
        if session.is_parked() {
            session.unpark_to(self.model.device)?;
        }
        let pipeline = self
            .model
            .pipeline
            .lock()
            .map_err(|_| LlmError("pipeline mutex poisoned".into()))?;
        let cfg = GenerationConfig { constraint: self.constraint.clone(), uncensored: self.uncensored,
            max_new_tokens: self.opts.max_new_tokens,
            temperature: self.opts.temperature,
            top_k: self.opts.top_k,
            top_p: self.opts.top_p,
            min_p: self.opts.min_p,
            repetition_penalty: self.opts.repeat_penalty,
            repeat_last_n: self.opts.repeat_last_n,
            presence_penalty: self.opts.presence_penalty,
            frequency_penalty: self.opts.frequency_penalty,
            seed: self.opts.seed,
            eos_token_id: None,
            eos_token_ids: self.stop_tokens.clone(),
            max_seq: Some(session.ctx_tokens),
            prefill_batch: prefill_chunk_size(),
        };
        let mut sink = DeltaSink {
            tokenizer,
            on_token,
            acc: Vec::new(),
            inc: IncrementalDecode::default(),
            decoded: String::new(),
            stop_sequences: &self.stop_sequences,
            interrupt: self.interrupt.as_deref(),
        };
        match &*pipeline {
            LlmPipeline::Qwen4Exp(p) => {
                let SessionKind::Qwen4Exp(s) = &mut session.kind else {
                    return Err(LlmError("префикс-KV: сессия от другой модели".into()));
                };
                let inputs = qwen4_media_inputs(p, media)?;
                let (_, _, reuse) = p
                    .generate_cached_media_streaming(s, prompt_ids, &inputs, cfg, &mut sink)
                    .map_err(|e| LlmError(e.to_string()))?;
                Ok(reuse)
            }
            LlmPipeline::Ling32(p) => {
                let SessionKind::Ling32(s) = &mut session.kind else {
                    return Err(LlmError("префикс-KV: сессия от другой модели".into()));
                };
                let inputs = ling32_media_inputs(p, media)?;
                let (_, _, reuse) = p
                    .generate_cached_media_streaming(s, prompt_ids, &inputs, &cfg, &mut sink)
                    .map_err(|e| LlmError(e.to_string()))?;
                Ok(reuse)
            }
            LlmPipeline::Hybrid(p) => {
                if !matches!(session.kind, SessionKind::Hybrid { .. }) {
                    return Err(LlmError("префикс-KV: сессия от другой модели".into()));
                }
                let inputs = hybrid_media_inputs(p, media)?;
                let pairs: Vec<(u32, &Tensor)> = inputs.iter().map(|m| (m.pad, &m.embeds)).collect();
                let ids = p.maybe_prepend_bos(prompt_ids);
                let resume_at = session.resume_at.take().map(|n| n + ids.len() - prompt_ids.len());
                let reuse = session.reusable_media(&ids, &pairs);
                if reuse > 0 {
                    session.kv.seq_len = reuse;
                    let SessionKind::Hybrid { snap, .. } = &mut session.kind else {
                        unreachable!("проверено выше")
                    };
                    if let Some(sn) = snap.as_ref() {
                        session
                            .kv
                            .restore_linear(sn)
                            .map_err(|e| LlmError(e.to_string()))?;
                    }
                } else {
                    session.reset_for_full();
                }
                let LlmKvSession { kv, ids: sess_ids, kind, .. } = &mut *session;
                let SessionKind::Hybrid { snap, mtp_synced, .. } = kind else {
                    unreachable!("проверено выше")
                };
                // Кэш MTP-головы этот ход не ведёт — текстовый MTP-путь после
                // него обязан префиллить заново.
                *mtp_synced = false;
                let mut new_snap: Option<Vec<LinearSnapshot>> = None;
                let mut new_len = 0usize;
                let res = p.generate_with_media_resume(
                    kv,
                    &ids,
                    &inputs,
                    cfg,
                    &mut sink,
                    resume_at,
                    Some(&mut |at: usize, kv_at: &LlmKvCache| {
                        new_snap = Some(kv_at.snapshot_linear_full()?);
                        new_len = at;
                        Ok(())
                    }),
                );
                // Точка возврата обновляется, только если движок её снял (см.
                // текстовый путь): иначе прежняя остаётся префиксом промпта.
                if let Some(sn) = new_snap {
                    *snap = Some(sn);
                    *sess_ids = ids[..new_len].to_vec();
                }
                session.remember_media(&pairs);
                match res {
                    Ok(_) => Ok(reuse),
                    Err(e) => Err(LlmError(e.to_string())),
                }
            }
            LlmPipeline::MuseGlimmer(p) => {
                if !matches!(session.kind, SessionKind::Muse { .. }) {
                    return Err(LlmError("префикс-KV: сессия от другой модели".into()));
                }
                let pairs = muse_media_inputs(p, media)?;
                let refs: Vec<(u32, &Tensor)> = pairs.iter().map(|(pad, t)| (*pad, t)).collect();
                let ids = p.maybe_prepend_bos(prompt_ids);
                let reuse = session.reusable_media(&ids, &refs);
                if reuse > 0 {
                    session.kv.seq_len = reuse;
                } else {
                    session.reset_for_full();
                }
                // Контекст DFlash-драфтера медиа-ход не ведёт: сбрасываем, чтобы
                // текстовый greedy-ход после него не откатился на чужую границу.
                if let SessionKind::Muse { dcache: Some(d) } = &mut session.kind {
                    d.reset();
                }
                let res = p
                    .generate_with_media_resume(&mut session.kv, &ids, &refs, cfg, &mut sink)
                    .map(|_| ());
                // У Muse точка возврата — весь промпт (см. текстовый путь).
                // Точка возврата — только после успешного хода: при ошибке посреди
                // префилла KV дописан не до конца, и следующий ход, решив, что
                // промпт в кэше, читал бы недописанные строки.
                if res.is_ok() {
                    session.ids = ids;
                    session.remember_media(&refs);
                } else {
                    session.ids.clear();
                    session.media.clear();
                }
                match res {
                    Ok(()) => Ok(reuse),
                    Err(e) => Err(LlmError(e.to_string())),
                }
            }
            LlmPipeline::Gemma4(p) => {
                if !matches!(session.kind, SessionKind::Plain) {
                    return Err(LlmError("префикс-KV: сессия от другой модели".into()));
                }
                let inputs = gemma4_media_inputs(p, media)?;
                let pairs: Vec<(u32, &Tensor)> = inputs.iter().map(|m| (m.pad, &m.embeds)).collect();
                let reuse = session.reusable_media(prompt_ids, &pairs);
                if reuse > 0 {
                    session.kv.seq_len = reuse;
                } else {
                    session.reset_for_full();
                }
                let res = p
                    .generate_media_resume(&mut session.kv, prompt_ids, &inputs, cfg, &mut sink)
                    .map(|_| ());
                // Точка возврата — только после успешного хода: при ошибке посреди
                // префилла KV дописан не до конца, и следующий ход, решив, что
                // промпт в кэше, читал бы недописанные строки.
                if res.is_ok() {
                    session.ids = prompt_ids.to_vec();
                    session.remember_media(&pairs);
                } else {
                    session.ids.clear();
                    session.media.clear();
                }
                match res {
                    Ok(()) => Ok(reuse),
                    Err(e) => Err(LlmError(e.to_string())),
                }
            }
            // Inkling-2: картинки и их отпечатки — в своей сессии (и в точке
            // возврата), кэш — целиком либо от точки возврата; граница
            // `set_resume_at` переводится в строки развёрнутого промпта
            // внутри хода. Из кэша — в токенах `prompt_ids`:
            // пересчитано столько же, сколько у развёрнутого промпта.
            LlmPipeline::Inkling2(p) => {
                let SessionKind::Inkling2(s) = &mut session.kind else {
                    return Err(LlmError("префикс-KV: сессия от другой модели".into()));
                };
                if media.iter().any(|m| m.kind != MediaKind::Image) {
                    return Err(LlmError("Inkling-2 принимает только картинки".into()));
                }
                let images = media
                    .iter()
                    .map(|m| Ok((&m.embeds, embeds_hash(&m.embeds, m.embeds.dims()[0])?)))
                    .collect::<Result<Vec<_>, LlmError>>()?;
                let (_, st, reuse) = p
                    .generate_cached_media_streaming(s, prompt_ids, &images, &cfg, &mut sink)
                    .map_err(|e| LlmError(e.to_string()))?;
                Ok(prompt_ids.len().saturating_sub(st.prompt_tokens - reuse))
            }
            // Hy4: картинки со своими сетками (позиции M-RoPE), отпечатки — для
            // переиспользования префикса.
            LlmPipeline::Hy4(p) => {
                let SessionKind::Hy4(s) = &mut session.kind else {
                    return Err(LlmError("префикс-KV: сессия от другой модели".into()));
                };
                if media.iter().any(|m| m.kind != MediaKind::Image) {
                    return Err(LlmError("Hy4-flash принимает только картинки".into()));
                }
                let images = media
                    .iter()
                    .map(|m| Ok((&m.embeds, embeds_hash(&m.embeds, m.embeds.dims()[0])?, m.grid_hw)))
                    .collect::<Result<Vec<_>, LlmError>>()?;
                let (_, _, reuse) = p
                    .generate_cached_media_streaming(s, prompt_ids, &images, &cfg, &mut sink)
                    .map_err(|e| LlmError(e.to_string()))?;
                Ok(reuse)
            }
            // Mistral 5: отпечатки картинок — чтобы взять префикс из кэша, только
            // пока картинки в нём те же (состояние GDP назад не откатывается).
            LlmPipeline::Mistral5(p) => {
                let SessionKind::Mistral5(s) = &mut session.kind else {
                    return Err(LlmError("префикс-KV: сессия от другой модели".into()));
                };
                if media.iter().any(|m| m.kind != MediaKind::Image) {
                    return Err(LlmError("Mistral 5 принимает только картинки".into()));
                }
                let images = media
                    .iter()
                    .map(|m| Ok((&m.embeds, embeds_hash(&m.embeds, m.embeds.dims()[0])?)))
                    .collect::<Result<Vec<_>, LlmError>>()?;
                let (_, _, reuse) = p
                    .generate_cached_media_streaming(s, prompt_ids, &images, &cfg, &mut sink)
                    .map_err(|e| LlmError(e.to_string()))?;
                Ok(reuse)
            }
            _ => Err(LlmError("префикс-KV с медиа: архитектура не поддержана".into())),
        }
    }

    /// Стриминг по промпту с медиа-вложениями.
    ///
    /// `media` перечисляется **в том же порядке, в каком блоки-заполнители
    /// стоят в промпте**: эмбеддинги одной модальности склеиваются по этому
    /// порядку и разбираются курсором по прогонам её токена-заполнителя.
    /// Спекулятивные пути (DFlash / lookup / CUDA-graph) на медиа-промпте не
    /// применяются — prefill идёт по готовым эмбеддингам.
    pub fn generate_streaming_media<F>(
        &mut self,
        prompt_ids: &[u32],
        tokenizer: &LlmTokenizer,
        media: &[&MediaEmbedding],
        mut on_token: F,
    ) -> Result<(), LlmError>
    where
        F: FnMut(u32, &str) -> bool,
    {
        let _ablit = if self.uncensored > 0.0 {
            let dirs = self.model.ensure_ablit(tokenizer);
            Some(synaptix_llm_common::ablit::enter(dirs.as_ref(), self.uncensored))
        } else {
            None
        };
        self.with_think_budget(prompt_ids, tokenizer, &mut on_token, |g, ids, _second, f| {
            g.generate_streaming_media_raw(ids, tokenizer, media, f)
        })
        .map(|_| ())
    }

    /// Учёт хода и бюджет размышлений для медиа-путей — как у текстового:
    /// токены, размышления ChatML (`</think>`), кто остановил; по исчерпании
    /// бюджета размышления закрываются за модель, и ход продолжается ответом
    /// вторым вызовом `run` (промпт + размышления + `</think>`; `second` =
    /// true). Без этого бюджет на медиа не действовал и THINK=1 на звуке
    /// уходил в размышления до предела.
    fn with_think_budget<R>(
        &mut self,
        prompt_ids: &[u32],
        tokenizer: &LlmTokenizer,
        on_token: &mut dyn FnMut(u32, &str) -> bool,
        mut run: impl FnMut(&mut Self, &[u32], bool, &mut dyn FnMut(u32, &str) -> bool) -> Result<R, LlmError>,
    ) -> Result<R, LlmError> {
        self.finish = GenerationFinish::default();
        let single = |s: &str| match tokenizer.encode(s) {
            Ok(ids) if ids.len() == 1 => Some(ids[0]),
            _ => None,
        };
        let tags = crate::facade::chat::think_tags(tokenizer);
        let close = self.thinking.and_then(|_| single(tags.close)).filter(|&c| {
            let last = |t: u32| prompt_ids.iter().rposition(|&x| x == t);
            let open = single(tags.open).and_then(last);
            !matches!((open, last(c)), (Some(o), Some(cl)) if cl > o)
        });
        let max_new = self.opts.max_new_tokens;
        let budget = match (close, self.thinking) {
            (Some(_), Some(b)) if b > 0 && b < max_new => b,
            _ => 0,
        };
        struct T {
            n: usize,
            think: usize,
            inside: bool,
            last: Option<u32>,
            cb_stop: bool,
            over: bool,
            seq: Vec<u32>,
        }
        let mut t = T { n: 0, think: 0, inside: close.is_some(), last: None, cb_stop: false, over: false, seq: Vec::new() };
        let mut feed = |t: &mut T, id: u32, s: &str, budget: usize, on_token: &mut dyn FnMut(u32, &str) -> bool| -> bool {
            t.n += 1;
            t.last = Some(id);
            t.seq.push(id);
            if t.inside {
                if Some(id) == close {
                    t.inside = false;
                } else {
                    t.think += 1;
                }
            }
            if !on_token(id, s) {
                t.cb_stop = true;
                return false;
            }
            if budget > 0 && t.inside && t.think >= budget {
                t.over = true;
                return false;
            }
            true
        };
        let mut r = run(self, prompt_ids, false, &mut |id, s| feed(&mut t, id, s, budget, on_token));
        if r.is_ok() && t.over && !t.cb_stop {
            let forced = tokenizer.encode(tags.forced).map_err(|e| LlmError(e.to_string()))?;
            let mut prompt2 = Vec::with_capacity(prompt_ids.len() + t.seq.len() + forced.len());
            prompt2.extend_from_slice(prompt_ids);
            prompt2.extend_from_slice(&t.seq);
            let mut go = true;
            for id in &forced {
                prompt2.push(*id);
                if go {
                    let piece = tokenizer.decode(&[*id]).unwrap_or_default();
                    go = feed(&mut t, *id, &piece, 0, on_token);
                }
            }
            t.inside = false;
            self.finish.thinking_forced = true;
            if go {
                self.opts.max_new_tokens = max_new.saturating_sub(t.n).max(1);
                r = run(self, &prompt2, true, &mut |id, s| feed(&mut t, id, s, 0, on_token));
                self.opts.max_new_tokens = max_new;
            }
        }
        self.finish.tokens = t.n;
        self.finish.thinking_tokens = t.think;
        self.finish.thinking_open = t.inside;
        self.finish.reason = if t.cb_stop {
            FinishReason::Callback
        } else if t.last.is_some_and(|x| self.stop_tokens.contains(&x)) {
            FinishReason::Eos
        } else if t.n >= max_new {
            FinishReason::Length
        } else {
            FinishReason::Stop
        };
        r
    }

    fn generate_streaming_media_raw<F>(
        &mut self,
        prompt_ids: &[u32],
        tokenizer: &LlmTokenizer,
        media: &[&MediaEmbedding],
        on_token: F,
    ) -> Result<(), LlmError>
    where
        F: FnMut(u32, &str) -> bool,
    {
        let _runtime = self.model.runtime_scope();
        if media.is_empty() {
            return Err(LlmError("generate_streaming_media без вложений".into()));
        }
        let kv_tokens = self.opts.max_seq_len.max(1).min(prompt_ids.len() + self.opts.max_new_tokens + 1);
        self.model.fit_vram(self.model.kv_session_bytes(kv_tokens), prompt_ids.len());

        let cfg = GenerationConfig { constraint: self.constraint.clone(), uncensored: self.uncensored,
            max_new_tokens: self.opts.max_new_tokens,
            temperature: self.opts.temperature,
            top_k: self.opts.top_k,
            top_p: self.opts.top_p,
            min_p: self.opts.min_p,
            repetition_penalty: self.opts.repeat_penalty,
            repeat_last_n: self.opts.repeat_last_n,
            presence_penalty: self.opts.presence_penalty,
            frequency_penalty: self.opts.frequency_penalty,
            seed: self.opts.seed,
            eos_token_id: None,
            eos_token_ids: self.stop_tokens.clone(),
            max_seq: Some(self.opts.max_seq_len.max(1)),
            prefill_batch: prefill_chunk_size(),
        };

        let mut sink = DeltaSink {
            tokenizer,
            on_token,
            acc: Vec::new(),
            inc: IncrementalDecode::default(),
            decoded: String::new(),
            stop_sequences: &self.stop_sequences,
            interrupt: self.interrupt.as_deref(),
        };

        let pipeline = self
            .model
            .pipeline
            .lock()
            .map_err(|_| LlmError("pipeline mutex poisoned".into()))?;
        pipeline.generate_streaming_media(prompt_ids, media, cfg, &mut sink)
    }
}

/// Медиа-входы Qwen4Exp: эмбеддинги по модальности в порядке появления в
/// промпте плюс трёхмерная сетка каждого блока для M-RoPE (блок картинки и
/// блок группы кадров — `t = 1`).
fn qwen4_media_inputs(
    p: &Qwen4ExpPipeline,
    media: &[&MediaEmbedding],
) -> Result<Vec<Qwen4MediaInput>, LlmError> {
    let mut inputs: Vec<Qwen4MediaInput> = Vec::new();
    for (kind, pad) in [
        (MediaKind::Image, p.config.image_token_id),
        (MediaKind::Video, p.config.video_token_id),
    ] {
        let Some(embeds) = concat_media(media, kind)? else { continue };
        let pad = pad.ok_or_else(|| {
            LlmError(format!("config.json без id заполнителя для {kind:?}"))
        })?;
        let grids: Vec<mrope::Grid3> = media
            .iter()
            .filter(|m| m.kind == kind)
            .flat_map(|m| {
                std::iter::repeat_n(mrope::Grid3::image(m.grid_hw.0, m.grid_hw.1), m.blocks)
            })
            .collect();
        inputs.push(Qwen4MediaInput { pad, embeds, grids });
    }
    Ok(inputs)
}

/// Медиа-входы Ling-3.2-Air: склеенные эмбеддинги по модальности и сетка `(h, w)`
/// каждого блока (картинки или группы кадров видео) для 3D M-RoPE.
fn ling32_media_inputs(
    p: &Ling32Pipeline,
    media: &[&MediaEmbedding],
) -> Result<Vec<Ling32MediaInput>, LlmError> {
    let mut inputs: Vec<Ling32MediaInput> = Vec::new();
    for (kind, pad) in [
        (MediaKind::Image, p.config().image_token_id),
        (MediaKind::Video, p.config().video_token_id),
    ] {
        let Some(embeds) = concat_media(media, kind)? else { continue };
        let pad = pad.ok_or_else(|| {
            LlmError(format!("config.json без id заполнителя для {kind:?}"))
        })?;
        let grids: Vec<(usize, usize)> = media
            .iter()
            .filter(|m| m.kind == kind)
            .flat_map(|m| std::iter::repeat_n(m.grid_hw, m.blocks))
            .collect();
        inputs.push(Ling32MediaInput { pad, embeds, grids });
    }
    Ok(inputs)
}

/// Медиа-входы гибрида: по модальности — склейка эмбеддингов плюс сетка
/// каждого блока (у видео — одна на каждую группу кадров) для M-RoPE.
fn hybrid_media_inputs(
    p: &HybridPipeline,
    media: &[&MediaEmbedding],
) -> Result<Vec<MediaInput>, LlmError> {
    let mut inputs: Vec<MediaInput> = Vec::new();
    for (kind, pad) in [
        (MediaKind::Image, p.config.image_token_id),
        (MediaKind::Video, p.config.video_token_id),
    ] {
        let Some(embeds) = concat_media(media, kind)? else { continue };
        let pad = pad.ok_or_else(|| {
            LlmError(format!("config.json без id заполнителя для {kind:?}"))
        })?;
        let grids: Vec<(usize, usize)> = media
            .iter()
            .filter(|m| m.kind == kind)
            .flat_map(|m| std::iter::repeat_n(m.grid_hw, m.blocks))
            .collect();
        let layouts = media
            .iter()
            .filter(|m| m.kind == kind)
            .filter_map(|m| m.layout.clone())
            .collect();
        // Deepstack картинок Qwen3-VL — у всех картинок сразу, по слотам.
        let mut deepstack = Vec::new();
        let ds: Vec<&MediaEmbedding> = media.iter().copied().filter(|m| m.kind == kind && !m.deepstack.is_empty()).collect();
        if kind == MediaKind::Image && !ds.is_empty() {
            if ds.len() != media.iter().filter(|m| m.kind == kind).count() {
                return Err(LlmError("deepstack есть не у всех картинок".into()));
            }
            for i in 0..ds[0].deepstack.len() {
                let parts: Vec<&Tensor> = ds.iter().map(|m| &m.deepstack[i]).collect();
                deepstack.push(Tensor::cat(&parts, 0).map_err(|e| LlmError(e.to_string()))?);
            }
        }
        inputs.push(MediaInput { pad, embeds, grids, layouts, deepstack });
    }
    // Звук — отдельные вложения и дорожки видео, в порядке появления в
    // промпте; позиции у аудиотокенов текстовые (без сетки, см. M-RoPE).
    let audio: Vec<&Tensor> = media
        .iter()
        .filter_map(|m| match m.kind {
            MediaKind::Audio => Some(&m.embeds),
            _ => m.audio.as_ref(),
        })
        .collect();
    if !audio.is_empty() {
        let pad = p
            .config
            .audio_token_id
            .ok_or_else(|| LlmError("config.json без audio_token_id".into()))?;
        let embeds = Tensor::cat(&audio, 0).map_err(|e| LlmError(e.to_string()))?;
        let mut input = MediaInput::new(pad, embeds, Vec::new());
        // Deepstack — у отдельного звука MOSS-Audio (у всех вложений сразу).
        let ds: Vec<&MediaEmbedding> = media.iter().copied().filter(|m| m.kind == MediaKind::Audio && !m.deepstack.is_empty()).collect();
        if !ds.is_empty() {
            let k = ds[0].deepstack.len();
            for i in 0..k {
                let parts: Vec<&Tensor> = ds.iter().map(|m| &m.deepstack[i]).collect();
                input.deepstack.push(Tensor::cat(&parts, 0).map_err(|e| LlmError(e.to_string()))?);
            }
        }
        inputs.push(input);
    }
    Ok(inputs)
}

/// Медиа-входы Muse-Glimmer: пары «заполнитель → склейка эмбеддингов
/// модальности» — картинки под `image_token_id`, видео под `video_token_id`.
fn muse_media_inputs(
    p: &MusePipeline,
    media: &[&MediaEmbedding],
) -> Result<Vec<(u32, Tensor)>, LlmError> {
    let mut pairs = Vec::new();
    if let Some(t) = concat_media(media, MediaKind::Image)? {
        let pad = p
            .config
            .image_token_id
            .ok_or_else(|| LlmError("config.json без image_token_id".into()))?;
        pairs.push((pad, t));
    }
    if let Some(t) = concat_media(media, MediaKind::Video)? {
        let pad = p
            .config
            .video_token_id
            .ok_or_else(|| LlmError("config.json без video_token_id".into()))?;
        pairs.push((pad, t));
    }
    if pairs.is_empty() {
        return Err(LlmError("generate_streaming_media без вложений".into()));
    }
    Ok(pairs)
}

/// Медиа-входы Gemma-4: только картинки, один заполнитель.
fn gemma4_media_inputs(
    p: &Gemma4Pipeline,
    media: &[&MediaEmbedding],
) -> Result<Vec<Gemma4MediaInput>, LlmError> {
    let Some(embeds) = concat_media(media, MediaKind::Image)? else {
        return Err(LlmError("Gemma-4 принимает только картинки".into()));
    };
    let pad = p
        .config
        .image_token_id
        .ok_or_else(|| LlmError("config.json без image_token_id".into()))?;
    Ok(vec![Gemma4MediaInput { pad, embeds }])
}

/// Склеивает эмбеддинги одной модальности в порядке следования вложений.
/// `None` — вложений этой модальности нет.
fn concat_media(media: &[&MediaEmbedding], kind: MediaKind) -> Result<Option<Tensor>, LlmError> {
    let parts: Vec<&Tensor> = media
        .iter()
        .filter(|m| m.kind == kind)
        .map(|m| &m.embeds)
        .collect();
    match parts.len() {
        0 => Ok(None),
        1 => Ok(Some(parts[0].clone())),
        _ => Tensor::cat(&parts, 0)
            .map(Some)
            .map_err(|e| LlmError(format!("media cat: {e}"))),
    }
}

/// Sink, восстанавливающий текстовую дельту из id-токенов нативного стрима.
/// На каждый токен: накапливает id, декодит весь буфер, диффит против прежнего
/// decoded → дельта. Зовёт `on_token(id, delta)`; `false` → отмена. Накопленный
/// текст сверяется со стоп-строками (`</tool_call>` и т.п.) — совпадение → стоп.
/// Точка возврата после хода: промпт и сгенерированные токены — ровно те, что
/// легли в кэш (`kv_len`; последний выданный токен кэш ещё не видел). Если
/// шаблон повторяет ответ в истории дословно (Llama, Gemma-3), следующий ход
/// не префиллит его заново; если нет — общий префикс оборвётся раньше
/// (`LlmKvSession::reusable`), ничего не ломая.
fn kv_ids(prompt: &[u32], generated: &[u32], kv_len: usize) -> Vec<u32> {
    let mut v = Vec::with_capacity(prompt.len() + generated.len());
    v.extend_from_slice(prompt);
    v.extend_from_slice(generated);
    v.truncate(kv_len);
    v
}

struct DeltaSink<'t, 's, F: FnMut(u32, &str) -> bool> {
    tokenizer: &'t LlmTokenizer,
    on_token: F,
    acc: Vec<u32>,
    inc: IncrementalDecode,
    /// Всё, что ушло наружу (для стоп-строк).
    decoded: String,
    stop_sequences: &'s [String],
    interrupt: Option<&'s dyn Fn() -> bool>,
}

impl<'t, 's, F: FnMut(u32, &str) -> bool> StreamSink for DeltaSink<'t, 's, F> {
    fn interrupted(&mut self) -> bool {
        self.interrupt.is_some_and(|f| f())
    }

    fn on_token(&mut self, token_id: u32) -> bool {
        self.acc.push(token_id);
        let tokenizer = self.tokenizer;
        let delta = self.inc.step(&self.acc, |ids| tokenizer.decode(ids).ok());
        self.decoded.push_str(&delta);

        if !(self.on_token)(token_id, &delta) {
            return false;
        }
        // Стоп-строка может оказаться не в самом конце: BPE склеивает её
        // хвост со следующими символами (`</tool_call>` + `\n` одним
        // токеном), и `ends_with` её пропускал. Ищем в окне «свежая дельта +
        // длина стопа».
        for stop in self.stop_sequences {
            let from = self.decoded.len().saturating_sub(delta.len() + stop.len());
            let from = self.decoded.floor_char_boundary(from);
            if self.decoded[from..].contains(stop.as_str()) {
                return false;
            }
        }
        true
    }
}

/// Инкрементальный детокенайзер — как `DecodeStream` в HF tokenizers.
/// Раньше на каждый токен декодировался весь ответ (O(n²): на ответах в
/// 10–16k токенов это заметно съедало ток/с). Здесь декодируется окно
/// `[prefix_offset..]` и вычитается декод `[prefix_offset..read_offset)`:
/// оба с одной и той же стартовой позиции, поэтому SentencePiece-правила
/// начала строки (срезанный ведущий пробел) у них совпадают.
///
/// Байтовый BPE режет многобайтовые символы (эмодзи, CJK) на несколько
/// токенов, и декод частичной последовательности ставит в хвост U+FFFD «�».
/// Такой хвост придерживается: дельта пустая, окно не сдвигается, символ
/// уйдёт целиком со следующим токеном.
#[derive(Default)]
struct IncrementalDecode {
    prefix_offset: usize,
    read_offset: usize,
}

impl IncrementalDecode {
    fn step(&mut self, acc: &[u32], decode: impl Fn(&[u32]) -> Option<String>) -> String {
        let (Some(prefix), Some(text)) = (
            decode(&acc[self.prefix_offset..self.read_offset]),
            decode(&acc[self.prefix_offset..]),
        ) else {
            return String::new();
        };
        if text.ends_with('\u{FFFD}') || text.len() <= prefix.len() {
            return String::new();
        }
        let delta = if text.starts_with(prefix.as_str()) {
            text[prefix.len()..].to_string()
        } else {
            // Декод окна «переписал» префикс (нормализация токенайзера) —
            // дельту не выдумываем, просто сдвигаем окно.
            String::new()
        };
        self.prefix_offset = self.read_offset;
        self.read_offset = acc.len();
        delta
    }
}

#[cfg(test)]
mod stream_delta_tests {
    use super::IncrementalDecode;

    /// HF-каталог из одного config.json — `optimal_profile` читает только его.
    fn model_dir(model_type: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "synaptix-optimal-profile-{model_type}-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), format!("{{\"model_type\":\"{model_type}\"}}")).unwrap();
        dir
    }

    /// KV в MXFP8 — у всех LLM (07.09.2026), спекуляция — у гибрида и
    /// Muse-Glimmer, у Qwen4Exp и dense-Qwen3 её нет.
    #[test]
    fn optimal_profile_quantizes_kv_for_every_arch() {
        use super::{optimal_profile, KvDtypePolicy};
        for (model_type, speculation) in [
            ("qwen3_5", true),
            ("qwen3", false),
            ("qwen4_exp", false),
            ("muse_glimmer", true),
            ("llama", false),
        ] {
            let dir = model_dir(model_type);
            let p = optimal_profile(&dir);
            let want = if super::KV_MXFP8_DISABLED { KvDtypePolicy::F16 } else { KvDtypePolicy::MXFP8 };
            assert_eq!(p.policy.kv_dtype, want, "{model_type}");
            assert_eq!(p.speculation, speculation, "{model_type}");
            assert_eq!(p.policy.preset_name, "optimal", "{model_type}");
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// Токены — байтовые куски; декод — склейка с заменой битого UTF-8 на
    /// «�», как у байтового BPE.
    fn run(tokens: &[&[u8]]) -> (Vec<String>, String) {
        let vocab: Vec<Vec<u8>> = tokens.iter().map(|t| t.to_vec()).collect();
        let decode = |ids: &[u32]| {
            let bytes: Vec<u8> = ids.iter().flat_map(|&i| vocab[i as usize].clone()).collect();
            Some(String::from_utf8_lossy(&bytes).into_owned())
        };
        let mut inc = IncrementalDecode::default();
        let mut acc = Vec::new();
        let mut out = String::new();
        let deltas = (0..tokens.len() as u32)
            .map(|i| {
                acc.push(i);
                let d = inc.step(&acc, decode);
                out.push_str(&d);
                d
            })
            .collect();
        (deltas, out)
    }

    #[test]
    fn plain_text_streams_as_diffs() {
        let (deltas, text) = run(&["При".as_bytes(), "вет".as_bytes(), b"!"]);
        assert_eq!(deltas, vec!["При", "вет", "!"]);
        assert_eq!(text, "Привет!");
    }

    #[test]
    fn split_emoji_is_held_back_then_emitted_whole() {
        let e = "😀".as_bytes();
        let (deltas, text) = run(&["Привет ".as_bytes(), &e[..2], &e[2..]]);
        assert_eq!(deltas, vec!["Привет ", "", "😀"]);
        assert_eq!(text, "Привет 😀");
    }

    #[test]
    fn multi_token_emoji_with_double_replacement() {
        let e = "🎉".as_bytes();
        let (deltas, text) = run(&["ок ".as_bytes(), &e[..1], &e[1..2], &e[2..]]);
        assert_eq!(deltas, vec!["ок ", "", "", "🎉"]);
        assert_eq!(text, "ок 🎉");
    }

    /// На настоящих токенайзерах (байтовый BPE Qwen, SentencePiece Gemma и
    /// Muse) склейка дельт равна полному декоду. Гейт — наличие бандлов.
    #[test]
    fn incremental_matches_full_decode_on_real_tokenizers() {
        use synaptix_tokenizer::{HfTokenizer, Tokenizer};
        let text = "Привет, мир! Hello   world — 🎉🥐 日本語のテキスト.\n\n```rust\nfn main() {}\n```\n  отступ, «кавычки» ,запятая";
        for name in ["qwen3.8-27b.syn", "gemma-4-26b-a4b-it.syn", "muse-glimmer-30b.syn", "ltx-gemma-3-12b-qat.syn"] {
            let bundle = std::path::Path::new("/run/media/storage/Нейросети/Модели").join(name);
            let Some(bytes) = crate::facade::arch::read_model_file(&bundle, "tokenizer.json") else {
                eprintln!("{name}: нет бандла — скип");
                continue;
            };
            let tok = HfTokenizer::from_bytes(&bytes).expect("tokenizer.json");
            let ids = tok.encode(text, false).expect("encode").ids.clone();
            let full = tok.decode(&ids, true).expect("decode");
            let mut inc = IncrementalDecode::default();
            let mut out = String::new();
            for n in 1..=ids.len() {
                out.push_str(&inc.step(&ids[..n], |w| tok.decode(w, true).ok()));
            }
            assert_eq!(out, full, "{name}");
        }
    }

    #[test]
    fn long_stream_equals_full_decode() {
        let pieces: Vec<Vec<u8>> = "Съешь же ещё этих мягких французских булок 🥐, да выпей чаю."
            .as_bytes()
            .chunks(3)
            .map(|c| c.to_vec())
            .collect();
        let refs: Vec<&[u8]> = pieces.iter().map(|p| p.as_slice()).collect();
        let (_, text) = run(&refs);
        assert_eq!(text, "Съешь же ещё этих мягких французских булок 🥐, да выпей чаю.");
    }
}

// ── Загрузка ────────────────────────────────────────────────────────────────

fn ensure_kernels_registered() {
    use std::sync::OnceLock;
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        synaptix_kernels_cpu::ensure_registered();
        synaptix_kernels_cuda::ensure_registered();
    });
}

fn build_facade(
    pipeline: LlmPipeline,
    path: &Path,
    device: Device,
    max_seq: Option<usize>,
    compute_dtype: DType,
) -> Result<(Llm, LlmTokenizer), LlmError> {
    let tokenizer = build_tokenizer(path)?;
    let specials = tokenizer.special_tokens().clone();
    let eos_ids = build_eos_ids(&tokenizer, &specials, path);
    let vocab_size = tokenizer.vocab_size(true);
    let template = load_template_source(path)
        .map(|src| ChatTemplate::from_source_with_specials(src, specials.clone()));
    let reasoning = template
        .as_ref()
        .and_then(|t| super::super::sampling::reasoning_levels(detect_llm_arch(path).ok(), t.source()));

    let capacity = pipeline.rope_capacity();
    let max_seq_len = max_seq
        .or_else(|| config_max_seq(path))
        .map_or(capacity, |requested| requested.min(capacity));

    let probe = RuntimeProbe::of(&pipeline);
    let model = Llm {
        probe,
        pipeline: Mutex::new(pipeline),
        config: LlmConfig { max_seq_len },
        device,
        vocab_size,
        model_path: path.to_path_buf(),
        compute_dtype,
        runtime: Mutex::new(RuntimeOptions::current()),
        learned_reserve: std::sync::atomic::AtomicUsize::new(0),
        learned_act: std::sync::atomic::AtomicUsize::new(0),
        last_prefill: std::sync::atomic::AtomicUsize::new(0),
        regrow_after_prefill: std::sync::atomic::AtomicBool::new(false),
        ablit: Mutex::new(None),
        ablit_failed: std::sync::atomic::AtomicBool::new(false),
    };
    let tok = LlmTokenizer { tokenizer, template, reasoning, eos_ids, grammar_vocab: Default::default() };
    Ok((model, tok))
}

pub fn load_llm(
    path: &Path,
    device: Device,
    precision: PrecisionConfig,
    max_seq: Option<usize>,
) -> Result<(Llm, LlmTokenizer), LlmError> {
    ensure_kernels_registered();

    let _cpu_quant = cpu_quant_request(path, device, &precision);
    let arch = detect_llm_arch(path).map_err(LlmError)?;
    let _offload = vlm_offload_guard(path, device, arch);
    let pipeline = match arch {
        LlmArch::Qwen3 => Qwen3Pipeline::load_with_precision(path, device, precision, max_seq)
            .map(LlmPipeline::Qwen3)
            .map_err(|e| LlmError(format!("load qwen3: {e}")))?,
        LlmArch::Qwen4Exp => {
            Qwen4ExpPipeline::load_with_precision(path, device, precision, max_seq)
                .map(LlmPipeline::Qwen4Exp)
                .map_err(|e| LlmError(format!("load qwen4_exp: {e}")))?
        }
        // Веса modelopt NVFP4/MXFP8 исполняются как лежат — профиль точности
        // не применяется; MTP-голова в `mtp.safetensors` не грузится.
        // Ёмкость контекста — только предел роста сессий: режим памяти
        // (эксперты на карте / zero-copy, KV BF16 / MXFP8) следует за
        // фактической длиной сессии на карте (`synaptix_llm_inkling2::experts`).
        LlmArch::Inkling2 => Inkling2Pipeline::load_with_ctx(path, device, max_seq)
            .map(LlmPipeline::Inkling2)
            .map_err(|e| LlmError(format!("load inkling2: {e}")))?,
        // Hy4-flash: эксперты из бандла с кэшем на карте и зеркалом в RAM (сколько влезает).
        LlmArch::Hy4Flash => Hy4Pipeline::load(path, device, max_seq)
            .map(LlmPipeline::Hy4)
            .map_err(|e| LlmError(format!("load hy4-flash: {e}")))?,
        // GPT-OSS (120B/20B): нативные MXFP4 эксперты с zero-copy из закреплённой RAM + слоты VRAM.
        LlmArch::Mistral5 => Mistral5Pipeline::load(path, device, max_seq)
            .map(LlmPipeline::Mistral5)
            .map_err(|e| LlmError(format!("load mistral5: {e}")))?,
        LlmArch::GptOss => GptOssPipeline::load(path, device, max_seq)
            .map(LlmPipeline::GptOss)
            .map_err(|e| LlmError(format!("load gpt-oss: {e}")))?,
        // Ling-3.2-Air (128B): гибрид KDA + Absorbed MLA + MoE 512/8 NVFP4 zero-copy.
        LlmArch::Ling32 => Ling32Pipeline::load(path, device, max_seq)
            .map(LlmPipeline::Ling32)
            .map_err(|e| LlmError(format!("load ling32: {e}")))?,
        LlmArch::Hybrid => HybridPipeline::load_with_precision_mtp(
            path,
            device,
            precision,
            max_seq,
            mtp_enabled(),
        )
        .map(LlmPipeline::Hybrid)
        .map_err(|e| LlmError(format!("load hybrid: {e}")))?,
        LlmArch::Llama => LlamaPipeline::load_with_precision(path, device, precision, max_seq)
            .map(LlmPipeline::Llama)
            .map_err(|e| LlmError(format!("load llama: {e}")))?,
        LlmArch::Lfm3 => Lfm3Pipeline::load_with_precision(path, device, precision, max_seq)
            .map(LlmPipeline::Lfm3)
            .map_err(|e| LlmError(format!("load lfm3: {e}")))?,
        LlmArch::Gemma3 => GemmaPipeline::load_with_precision(path, device, precision, max_seq)
            .map(LlmPipeline::Gemma3)
            .map_err(|e| LlmError(format!("load gemma3: {e}")))?,
        LlmArch::Gemma4 => Gemma4Pipeline::load_with_precision(path, device, precision, max_seq)
            .map(LlmPipeline::Gemma4)
            .map_err(|e| LlmError(format!("load gemma4: {e}")))?,
        LlmArch::MuseGlimmer => {
            let mut p = MusePipeline::load_with_precision(path, device, precision, max_seq)
                .map_err(|e| LlmError(format!("load muse_glimmer: {e}")))?;
            if dflash_enabled() {
                match p.load_dflash(path, precision) {
                    Ok(true) => eprintln!("[synaptix] muse_glimmer: DFlash-драфтер подключён"),
                    Ok(false) => {}
                    Err(e) => eprintln!("[synaptix] muse_glimmer: DFlash пропущен: {e}"),
                }
            }
            LlmPipeline::MuseGlimmer(p)
        }
    };

    build_facade(pipeline, path, device, max_seq, precision.compute)
}

/// Запас VRAM на ход сверх KV: активации префилла, рабочие буферы ядер
/// (chunk_scan гибрида, workspace GEMM), кэши дескрипторов. 512 МБ — замер
/// Qwen3.8-27B: резидентно, префилл 14.7 тыс. токенов кусками. Лишний запас
/// дорог: каждый блок, отданный хосту, едет по PCIe на каждом токене (36 →
/// 11 ток/с при шести блоках). Ход, которому не хватило, служба повторяет,
/// отдав ещё блоки (`shed_blocks`). `SYN_VRAM_RESERVE_MB` — свой.
/// Байты башни зрения в бандле (`visual.*`, `vision_tower.*`, с квант-блобами).
fn vision_bytes(path: &Path) -> usize {
    let Ok(ld) = synaptix_io::weights::safetensors::SafetensorsLoader::open_bundle(path, None) else { return 0 };
    let names: Vec<String> = ld.infos().map(|(n, _, _)| n.to_string()).filter(|n| n.contains("visual.") || n.contains("vision_tower.")).collect();
    names
        .iter()
        .map(|n| ["", ".qpacked", ".qscales"].iter().filter_map(|suf| ld.raw_bytes(&format!("{n}{suf}")).map(|(d, _, _)| d.len())).sum::<usize>())
        .sum()
}

/// Нижний предел токенов картинки при повторах после нехватки VRAM.
const MIN_IMAGE_TOKENS_ON_OOM: usize = 256;
/// Нижняя планка бюджета видео при повторах после OOM: 4 группы × 64 токена
/// — ниже кадры сливаются в неразличимые миниатюры.
const MIN_VIDEO_TOKENS_ON_OOM: usize = 256;

/// Ошибка — нехватка памяти устройства (CUDA OOM в любом из видов текста).
fn is_oom(msg: &str) -> bool {
    msg.contains("OOM") || msg.contains("OUT_OF_MEMORY") || msg.to_ascii_lowercase().contains("out of memory")
}

fn vram_turn_reserve() -> usize {
    std::env::var("SYN_VRAM_RESERVE_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map(|mb| mb << 20)
        .unwrap_or(512usize << 20)
}

/// Режим размещения на время одной загрузки; при выходе — прежний.
struct OffloadGuard(synaptix_llm_common::model::OffloadMode);

impl Drop for OffloadGuard {
    fn drop(&mut self) {
        synaptix_llm_common::model::set_offload_mode(self.0);
    }
}

/// Модель со зрением и экспертами MoE на карте: эксперты уходят в RAM с
/// кэшем на карте, только если сама языковая модель на карту не влезает.
/// Башня зрения грузится по требованию на время кодирования картинки; если
/// ей рядом с резидентной моделью не хватит памяти, картинка кодируется с
/// меньшим числом токенов (`encode_image`), а не вся модель уходит в RAM:
/// у Ornith-1.5-35B-A3B это 12,5 ток/с вместо 136–161 на любом тексте.
/// Явно выбранный режим не трогаем.
fn vlm_offload_guard(path: &Path, device: Device, arch: LlmArch) -> Option<OffloadGuard> {
    use synaptix_llm_common::model::{offload_mode, set_offload_mode, OffloadMode};
    let Device::Cuda(ord) = device else { return None };
    if arch != LlmArch::Hybrid || offload_mode() != OffloadMode::Auto {
        return None;
    }
    // Только эксперты умеют жить в RAM с кэшем; у плотной модели «офлоад» —
    // это стрим блоков с хоста, в сто раз медленнее резидентной (0.8 против
    // 38 ток/с у Qwen3.8-27B) — ей лучше упереться в OOM башни, чем в это.
    if !HybridPipeline::bundle_has_vision(path) || !crate::facade::arch::has_moe_experts(path) {
        return None;
    }
    // Квантованный бандл — почти целиком веса; на карте они занимают ~10 %
    // сверх файла (перемешанные копии NVFP4, слабина пулов): 22.15 ГБ файла →
    // 24.2 ГБ VRAM у MiniCPM-V 4.7 35B (23.1 ГиБ по nvidia-smi).
    // Башня в бандле не на карте, пока нет картинки: её доля в файле не в счёт.
    let weights = (std::fs::metadata(path).ok()?.len() as usize).saturating_sub(vision_bytes(path));
    let resident = weights + weights / 20;
    let (free, _total) = synaptix_core::device::cuda::mem_info(ord).ok()?;
    if resident.saturating_add(vram_turn_reserve()) <= free {
        return None;
    }
    eprintln!(
        "[synaptix] {}: языковая часть {:.1} ГБ при {:.1} ГБ свободной VRAM на карту не влезет — эксперты в RAM с кэшем на карте",
        path.display(),
        weights as f64 / 1e9,
        free as f64 / 1e9
    );
    set_offload_mode(OffloadMode::Offload);
    Some(OffloadGuard(OffloadMode::Auto))
}

fn cpu_quant_request(
    path: &Path,
    device: Device,
    precision: &PrecisionConfig,
) -> Option<synaptix_io::weights::transcode::RequestGuard> {
    if !device.is_cpu() || path.is_dir() || !path.extension().is_some_and(|e| e == "syn") || !precision.any_quantized() {
        return None;
    }
    let q = |d: DType| d.is_quantized().then_some(d);
    let spec = synaptix_io::weights::transcode::TranscodeSpec {
        attn: q(precision.attn_w),
        mlp: q(precision.mlp_w),
        experts: q(precision.mlp_w),
        lm_head: q(precision.lm_head),
        embed: match precision.embed {
            d @ (DType::MXFP8 | DType::Sq { .. }) => Some(d),
            _ => None,
        },
        requant: false,
        quantize_dense: true,
        include: Vec::new(),
        vision: None,
        rules: Vec::new(),
        components: Vec::new(),
        deltas: None,
        origin: None,
    };
    Some(synaptix_io::weights::transcode::request(
        path,
        synaptix_io::weights::transcode::Request {
            spec,
            device,
            placement: synaptix_io::weights::transcode::Placement::Disk,
            progress: transcode_progress(),
        },
    ))
}

pub fn load_llm_with_policy(
    path: &Path,
    policy: QuantPolicy,
    device: &Device,
) -> Result<(Llm, LlmTokenizer), LlmError> {
    load_llm_full(path, policy, device, config_max_seq(path), RuntimeOptions::current())
}

/// Загрузка по политике квантов с явным окном контекста и настройками
/// генерации модели (они действуют уже при загрузке — подключать ли
/// MTP-голову и DFlash-драфтер — и остаются у неё).
pub fn load_llm_full(
    path: &Path,
    policy: QuantPolicy,
    device: &Device,
    max_seq: Option<usize>,
    runtime: RuntimeOptions,
) -> Result<(Llm, LlmTokenizer), LlmError> {
    let _scope = RuntimeScope::enter(runtime);
    let precision = policy.to_precision()?;
    // Веса (и транзиенты деквантизации/переквантизации) — в default-пул,
    // отдельно от пула активаций: смешанный пул за один длинный префилл
    // деградирует в «решето» и упирается в OOM при неизменном живом объёме
    // (см. `synaptix_core::device::cuda::activations_pool`).
    let _weights = synaptix_core::device::cuda::WeightsAllocGuard::for_device(*device);
    // Перекодировка квантованного источника в форматы политики: заявка
    // живёт до конца загрузки, её видят все открытия этого пути.
    let _transcode = (policy.transcode && !path.is_dir() && device.is_cuda()).then(|| {
        synaptix_io::weights::transcode::request(
            path,
            synaptix_io::weights::transcode::Request {
                spec: policy.transcode_spec(),
                device: *device,
                placement: synaptix_io::weights::transcode::Placement::Auto,
                progress: transcode_progress(),
            },
        )
    });
    load_llm(path, *device, precision, max_seq)
}

static TRANSCODE_PROGRESS: Mutex<Option<synaptix_io::weights::transcode::Progress>> = Mutex::new(None);

/// Колбэк прогресса перекодировки при загрузке (`(готово, всего, имя)`);
/// приложение ставит его до `load_llm_with_policy`.
pub fn set_transcode_progress(cb: Option<synaptix_io::weights::transcode::Progress>) {
    *TRANSCODE_PROGRESS.lock().unwrap_or_else(|e| e.into_inner()) = cb;
}

fn transcode_progress() -> Option<synaptix_io::weights::transcode::Progress> {
    TRANSCODE_PROGRESS.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Полный бандл с перекодированными весами (CLI `synaptix quantize`,
/// мастер synthos): см. `synaptix_io::weights::transcode::write_bundle`.
pub fn transcode_bundle(
    src: &Path,
    out: &Path,
    spec: &synaptix_io::weights::transcode::TranscodeSpec,
    device: Device,
    progress: Option<synaptix_io::weights::transcode::Progress>,
) -> Result<synaptix_io::weights::transcode::TranscodeReport, LlmError> {
    ensure_kernels_registered();
    let _weights = synaptix_core::device::cuda::WeightsAllocGuard::for_device(device);
    synaptix_io::weights::transcode::write_bundle(src, out, spec, device, progress).map_err(|e| LlmError(e.to_string()))
}

/// Токенов префилла всех языковых моделей процесса с запуска (растёт по
/// мере пройденных кусков) — для графика службы.
pub fn prefill_tokens_total() -> u64 {
    synaptix_llm_common::prefill_progress::total()
}

/// Бандл прямо из каталога HF (план упаковки): матрицы по `spec` кодируются
/// из оригинала, без промежуточного плотного `.syn`.
pub fn transcode_hf(
    src: &synaptix_bundle::PackPlan,
    out: &Path,
    spec: &synaptix_io::weights::transcode::TranscodeSpec,
    device: Device,
    progress: Option<synaptix_io::weights::transcode::Progress>,
) -> Result<synaptix_io::weights::transcode::TranscodeReport, LlmError> {
    ensure_kernels_registered();
    let _weights = synaptix_core::device::cuda::WeightsAllocGuard::for_device(device);
    synaptix_io::weights::transcode::write_bundle_hf(src, out, spec, device, progress).map_err(|e| LlmError(e.to_string()))
}

// ── Настройки генерации одной модели ────────────────────────────────────────

/// Настройки генерации модели поверх общих флагов процесса (`None` — как у
/// процесса). Служба держит несколько моделей сразу, и у каждой свой
/// выверенный профиль: на время генерации они ставятся потоку, поэтому
/// модели в разных потоках друг другу не мешают.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RuntimeOptions {
    /// CUDA-граф на декоде.
    pub graph_decode: Option<bool>,
    /// Спекулятивный декод (MTP у гибрида, DFlash у Muse-Glimmer).
    pub speculation: Option<bool>,
    pub layer_sync: Option<LayerSyncMode>,
}

impl RuntimeOptions {
    /// Всё задано — как в выверенном профиле.
    pub fn from_profile(p: &OptimalProfile) -> Self {
        Self { graph_decode: Some(p.graph_decode), speculation: Some(p.speculation), layer_sync: Some(p.layer_sync) }
    }

    /// Что действует в этом потоке сейчас (для новой модели — её исходное).
    fn current() -> Self {
        THREAD_RUNTIME.with(|r| r.get())
    }
}

fn layer_sync_code(m: LayerSyncMode) -> u8 {
    match m {
        LayerSyncMode::Auto => 0,
        LayerSyncMode::Off => 1,
        LayerSyncMode::On => 2,
    }
}

thread_local! {
    static THREAD_RUNTIME: std::cell::Cell<RuntimeOptions> = const {
        std::cell::Cell::new(RuntimeOptions { graph_decode: None, speculation: None, layer_sync: None })
    };
}

/// Настройки модели в потоке до конца области видимости.
pub struct RuntimeScope {
    prev: RuntimeOptions,
    prev_sync: Option<u8>,
}

impl RuntimeScope {
    pub fn enter(opts: RuntimeOptions) -> Self {
        let prev = THREAD_RUNTIME.with(|r| r.replace(opts));
        let prev_sync = synaptix_core::device::cuda::set_thread_layer_sync_mode(opts.layer_sync.map(layer_sync_code));
        Self { prev, prev_sync }
    }
}

impl Drop for RuntimeScope {
    fn drop(&mut self) {
        THREAD_RUNTIME.with(|r| r.set(self.prev));
        synaptix_core::device::cuda::set_thread_layer_sync_mode(self.prev_sync);
    }
}

impl Llm {
    pub fn runtime(&self) -> RuntimeOptions {
        *self.runtime.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Поменять настройки генерации. Спекуляция, выключенная при загрузке,
    /// включится только после перезагрузки (драфтер не загружен).
    pub fn set_runtime(&self, opts: RuntimeOptions) {
        *self.runtime.lock().unwrap_or_else(|e| e.into_inner()) = opts;
    }

    fn runtime_scope(&self) -> RuntimeScope {
        RuntimeScope::enter(self.runtime())
    }
}

// ── Рантайм-сеттеры (no-op: нативный synaptix управляет иначе) ───────────────

static MTP_ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

pub fn set_mtp_enabled(on: bool) {
    MTP_ENABLED.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn mtp_enabled() -> bool {
    THREAD_RUNTIME.with(|r| r.get().speculation).unwrap_or_else(|| MTP_ENABLED.load(std::sync::atomic::Ordering::Relaxed))
}

/// DFlash — блочный спекулятивный декод Muse-Glimmer на драфтере-ассистенте
/// (компонент `dflash` в бандле). Аналог MTP у гибрида: greedy-путь lossless.
static DFLASH_ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

pub fn set_dflash_enabled(on: bool) {
    DFLASH_ENABLED.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn dflash_enabled() -> bool {
    THREAD_RUNTIME.with(|r| r.get().speculation).unwrap_or_else(|| DFLASH_ENABLED.load(std::sync::atomic::Ordering::Relaxed))
}

static GRAPH_DECODE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_graph_decode_enabled(on: bool) {
    GRAPH_DECODE.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn graph_decode_enabled() -> bool {
    // `SYN_GRAPH_DECODE=1|0` — принудительно, поверх профиля и настроек
    // модели (замеры и отладка).
    if let Ok(v) = std::env::var("SYN_GRAPH_DECODE") {
        if v == "1" {
            return true;
        }
        if v == "0" {
            return false;
        }
    }
    THREAD_RUNTIME.with(|r| r.get().graph_decode).unwrap_or_else(|| GRAPH_DECODE.load(std::sync::atomic::Ordering::Relaxed))
}
static PREFILL_CHUNK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub fn set_prefill_chunk_size(size: usize) {
    PREFILL_CHUNK.store(size, std::sync::atomic::Ordering::Relaxed);
}

pub fn prefill_chunk_size() -> usize {
    PREFILL_CHUNK.load(std::sync::atomic::Ordering::Relaxed)
}
pub fn set_layer_sync_mode(mode: LayerSyncMode) {
    let code = match mode {
        LayerSyncMode::Auto => 0,
        LayerSyncMode::Off => 1,
        LayerSyncMode::On => 2,
    };
    synaptix_core::device::cuda::set_layer_sync_mode(code);
}

/// Отдать драйверу device-кэши CUDA-ядер (TMA-дескрипторы, MXFP8-скретчи).
/// Они живут в статиках и переживают выгрузку модели: мелкие, но рассыпаны по
/// сегментам mempool'а и не дают [`cuda_trim_pool`] вернуть зарезервированное.
/// Возвращает (сброшено дескрипторов, освобождено байт скретчей).
pub fn cuda_release_kernel_caches() -> (usize, usize) {
    synaptix_kernels_cuda::release_device_caches()
}

/// Сколько VRAM держат кэши, готовые подвинуться (кэш экспертов MoE, пустые
/// slab'ы его арены).
///
/// Планировщику контекста без этого числа память видится занятой: `cuMemGetInfo`
/// показывает 40 МБ свободных рядом с десятью гигабайтами, которые отдадут по
/// первой же просьбе, и бюджет KV выходит нулевым.
pub fn cuda_reclaimable_mb(ordinal: i32) -> usize {
    if ordinal < 0 {
        return 0;
    }
    synaptix_core::memory::reclaim::reclaimable(synaptix_core::device::Device::Cuda(
        ordinal as usize,
    )) / (1024 * 1024)
}

/// Попросить эти кэши освободить `want_mb`. Возвращает отданное, МБ.
///
/// Нужно ДО того, как жертвовать чем-то дорогим: пересчитать вытесненного
/// эксперта стоит миллисекунды, а посчитанный заново префикс-KV — секунды
/// префилла.
pub fn cuda_reclaim_mb(ordinal: i32, want_mb: usize) -> usize {
    if ordinal < 0 {
        return 0;
    }
    let device = synaptix_core::device::Device::Cuda(ordinal as usize);
    synaptix_core::memory::reclaim::reclaim(device, want_mb * 1024 * 1024) / (1024 * 1024)
}

/// Trim CUDA-mempool после Drop KV-кэша. На non-CUDA сборках `hard_trim_all_pools_device`
/// резолвится в no-op fallback, поэтому функция доступна безусловно.
pub fn cuda_trim_pool(ordinal: i32) -> u64 {
    if ordinal < 0 {
        return 0;
    }
    let ord = ordinal as usize;
    let free_of = || {
        synaptix_core::device::cuda::mem_info(ord)
            .map(|(free, _total)| free)
            .unwrap_or(0)
    };
    let before = free_of();
    if let Err(e) = synaptix_core::memory::cuda_pool::hard_trim_all_pools_device(ord) {
        eprintln!("[synaptix] cuda_trim_pool({ord}): {e}");
        return 0;
    }
    (free_of().saturating_sub(before) / (1024 * 1024)) as u64
}

impl LlmTokenizer {
    /// Ограничитель вывода JSON-схемой (`null`/`{}` — любой JSON). `trigger`
    /// — строка, после которой включается грамматика (`</think>` у думающих
    /// моделей с включёнными размышлениями).
    pub fn json_constraint(&self, schema: &serde_json::Value, trigger: Option<&str>) -> Result<synaptix_infer::structured::GrammarMatcher, LlmError> {
        use synaptix_infer::structured::{json_schema_grammar, GrammarMatcher, TokenVocab};
        let g = json_schema_grammar(schema).map_err(|e| LlmError(format!("JSON-схема: {e}")))?;
        let any = self.grammar_vocab.get_or_init(|| {
            let t0 = std::time::Instant::now();
            let v = TokenVocab::new(self.tokenizer.token_bytes_table(), self.eos_ids.clone());
            tracing::info!("словарь для грамматики: {} токенов за {:.0} мс", v.len(), t0.elapsed().as_secs_f64() * 1e3);
            std::sync::Arc::new(std::sync::Arc::new(v))
        });
        let vocab = any.downcast_ref::<std::sync::Arc<TokenVocab>>().expect("словарь грамматики").clone();
        let m = GrammarMatcher::new(std::sync::Arc::new(g), vocab);
        Ok(match trigger {
            Some(t) => match self.tokenizer.token_to_id(t) {
                Some(id) => m.with_trigger_token(id),
                None => m.with_trigger(t),
            },
            None => m,
        })
    }
}
