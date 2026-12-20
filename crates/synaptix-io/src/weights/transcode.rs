//! Перекодировка квантованных весов при загрузке и в файл (этап 4 плана
//! низкобитных квантов).
//!
//! Любой вес источника — блоки ggml из `.gguf`, NVFP4/MXFP8/SQ из `.syn`,
//! плотная матрица — деквантуется на карте в F16 и кодируется целевым
//! форматом (`Tensor::quantize_to`). Результат живёт **оверлеем** поверх
//! источника: [`SynBundleLoader`] при обращении к весу сперва смотрит в
//! оверлей и только потом в файл, поэтому модели, зеркала экспертов и
//! кэши ничего о перекодировке не знают.
//!
//! Где лежит оверлей, решает [`Placement`]: если целевой объём влезает в
//! свободную RAM за вычетом запаса — в памяти процесса (`Vec<u8>` на
//! тензор); иначе — в дисковом кэше: компактный `.syn` только с
//! перекодированными блобами и манифестом (`$XDG_CACHE_HOME/synaptix/
//! transcode/<ключ>.syn`), который открывается через mmap. Ключ кэша —
//! путь, размер и mtime источника плюс спецификация и версия энкодера.
//!
//! Заявка на перекодировку ставится на путь модели на время загрузки
//! ([`request`] → [`RequestGuard`]): все `SynBundleLoader::open` этого пути
//! (основной компонент, драфтер, башня зрения) получают один и тот же
//! оверлей. Отдельно [`write_bundle`] пишет полный самостоятельный бандл
//! (CLI `synaptix quantize`).

use std::collections::{BTreeMap, HashMap};
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use synaptix_bundle::inspect::{classify_in, LayerRole, QuantKind};
use synaptix_bundle::quant_layout::{format_key, MANIFEST_NAME};
use synaptix_bundle::{Bundle, BundleBuilder, FileTag, QuantEntry, QuantManifest, StDtype, StreamTensor, TensorStream, CAP_QUANT_WEIGHTS};
use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::quant::QuantWeight;
use synaptix_core::tensor::Tensor;

use super::syn_bundle::SynBundleLoader;
use super::WeightLoader;
use crate::error::{IoError, Result};

/// Версия энкодера/раскладки в ключе кэша: меняется — старые кэши не годятся.
pub const ENCODER_VERSION: u32 = 1;

/// Запас RAM, который перекодировка в памяти обязана оставить системе.
const RAM_RESERVE_BYTES: u64 = 6 << 30;

/// Что во что перекодировать. `None` у роли — оставить как есть.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranscodeSpec {
    pub attn: Option<DType>,
    pub mlp: Option<DType>,
    /// Стопки экспертов MoE (`[E, N, K]`).
    pub experts: Option<DType>,
    pub lm_head: Option<DType>,
    pub embed: Option<DType>,
    /// Перекодировать уже квантованные веса (двойной квант). Без этого
    /// перекодируются только плотные матрицы (см. `quantize_dense`).
    pub requant: bool,
    /// Квантовать плотные матрицы источника. При загрузке это не нужно —
    /// модель квантует их сама, — а писателю полного бандла нужно.
    pub quantize_dense: bool,
    pub include: Vec<String>,
    /// Башни зрения (`visual.*`, `vision_tower.*`): их матрицы.
    pub vision: Option<DType>,
    /// Правила по подстроке имени (`^…` — с начала), первое совпадение:
    /// формат заменяет ролевой у тензоров, которые квантуются и по роли
    /// (`.layers.0.` → MXFP8 у крайних слоёв); `+…` — принудительно, даже
    /// если роль тензор не квантует; `None` — оставить как есть.
    pub rules: Vec<(String, Option<DType>)>,
    /// Квантовать только эти компоненты бандла (`transformer`, `main`…);
    /// пусто — все. Остальные компоненты копируются как есть (VAE и т. п.).
    pub components: Vec<String>,
    /// Слияние адаптеров LoRA: к матрицам из набора прибавляется `s·B·A`
    /// перед квантом (формат — `deltas.format` или прежний).
    pub deltas: Option<WeightDeltas>,
    /// Внешний оригинал (каталог HF): квантованные в бандле веса, которые в
    /// нём есть, перекодируются из него, а не из бандла (без двойного
    /// кванта), — даже в тот же формат.
    pub origin: Option<Origin>,
}

/// Оригинал весов для перекодировки (сравнение — по каталогу).
#[derive(Debug, Clone)]
pub struct Origin(pub Arc<super::hf_origin::HfOrigin>);

impl PartialEq for Origin {
    fn eq(&self, other: &Self) -> bool {
        self.0.dir() == other.0.dir()
    }
}

impl Eq for Origin {}

/// Добавка LoRA к одной матрице `[n, k]`: `s · B[n, r] · A[r, k]` (F32).
#[derive(Clone)]
pub struct WeightDelta {
    pub a: Vec<f32>,
    pub b: Vec<f32>,
    pub r: usize,
    pub scale: f32,
}

/// Набор добавок по именам тензоров бандла (`….weight`).
#[derive(Clone)]
pub struct WeightDeltas {
    pub map: Arc<HashMap<String, WeightDelta>>,
    /// Формат изменённых матриц: `None` — прежний (квант остаётся квантом
    /// того же формата, плотная — плотной), иначе — этот (BF16 — плотно).
    pub format: Option<DType>,
}

impl std::fmt::Debug for WeightDeltas {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "WeightDeltas({} матриц, {:?})", self.map.len(), self.format)
    }
}

impl PartialEq for WeightDeltas {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.map, &other.map) && self.format == other.format
    }
}

impl Eq for WeightDeltas {}

impl WeightDeltas {
    /// Адаптер PEFT (`adapter_config.json` + `adapter_model.safetensors`):
    /// добавки `α/r · B·A` по именам матриц модели (`base_model.model.` снят,
    /// `….weight`). `format` — формат изменённых матриц (см. поле).
    pub fn from_peft_dir(dir: &Path, format: Option<DType>) -> Result<Self> {
        let e = |m: String| IoError::Bundle(m);
        let cfg: serde_json::Value = serde_json::from_slice(
            &std::fs::read(dir.join("adapter_config.json")).map_err(|x| e(format!("adapter_config.json: {x}")))?,
        )
        .map_err(|x| e(format!("adapter_config.json: {x}")))?;
        for k in ["use_dora", "use_rslora", "fan_in_fan_out"] {
            if cfg.get(k).and_then(|v| v.as_bool()).unwrap_or(false) {
                return Err(e(format!("adapter_config.json: {k} не поддерживается")));
            }
        }
        let r = cfg.get("r").and_then(|v| v.as_u64()).ok_or_else(|| e("adapter_config.json: нет r".into()))? as usize;
        let alpha = cfg.get("lora_alpha").and_then(|v| v.as_f64()).unwrap_or(r as f64) as f32;
        let scale = alpha / r as f32;
        let bytes = std::fs::read(dir.join("adapter_model.safetensors")).map_err(|x| e(format!("adapter_model.safetensors: {x}")))?;
        let st = safetensors::SafeTensors::deserialize(&bytes).map_err(|x| e(x.to_string()))?;
        let read = |name: &str| -> Result<(Vec<usize>, Vec<f32>)> {
            let v = st.tensor(name).map_err(|x| e(format!("{name}: {x}")))?;
            let data: Vec<f32> = match v.dtype() {
                safetensors::Dtype::F32 => v.data().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
                safetensors::Dtype::BF16 => v.data().chunks_exact(2).map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
                safetensors::Dtype::F16 => v.data().chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
                d => return Err(e(format!("{name}: тип {d:?}"))),
            };
            Ok((v.shape().to_vec(), data))
        };
        let mut map = HashMap::new();
        for name in st.names() {
            let Some(module) = name.strip_prefix("base_model.model.").and_then(|n| n.strip_suffix(".lora_A.weight")) else { continue };
            let (ash, a) = read(name)?;
            let (bsh, b) = read(&format!("base_model.model.{module}.lora_B.weight"))?;
            if ash.len() != 2 || bsh.len() != 2 || ash[0] != bsh[1] {
                return Err(e(format!("{module}: формы A {ash:?} и B {bsh:?} не согласованы")));
            }
            map.insert(format!("{module}.weight"), WeightDelta { a, b, r: ash[0], scale });
        }
        if map.is_empty() {
            return Err(e(format!("{}: в адаптере нет матриц LoRA", dir.display())));
        }
        Ok(Self { map: Arc::new(map), format })
    }
}

impl TranscodeSpec {
    /// Один формат на attn/mlp/экспертов/голову, эмбеддинг как есть.
    pub fn uniform(dt: DType) -> Self {
        Self {
            attn: Some(dt),
            mlp: Some(dt),
            experts: Some(dt),
            lm_head: Some(dt),
            embed: None,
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

    /// Ничего не трогать: компонент копируется как есть.
    pub fn keep() -> Self {
        Self { attn: None, mlp: None, experts: None, lm_head: None, embed: None, requant: false, quantize_dense: false, ..Self::uniform(DType::MXFP8) }
    }

    pub fn is_empty(&self) -> bool {
        self.attn.is_none() && self.mlp.is_none() && self.experts.is_none() && self.lm_head.is_none() && self.embed.is_none()
    }

    /// Целевой формат для тензора по его роли (`None` — не трогать).
    pub fn target_for(&self, name: &str, slices: usize) -> Option<DType> {
        if !self.include.is_empty() && !self.include.iter().any(|p| name.starts_with(p.as_str())) {
            return None;
        }
        // `+…` — принудительно (и для того, что роль не квантует); затем
        // `^префикс` — с начала имени, иначе подстрока.
        let hit = |p: &str| {
            let p = p.strip_prefix('+').unwrap_or(p);
            match p.strip_prefix('^') {
                Some(pre) => name.starts_with(pre),
                None => name.contains(p),
            }
        };
        let by_role = if slices > 1 || name.contains(".experts.") {
            self.experts
        } else {
            match classify_in(name, None) {
                LayerRole::Attention => self.attn,
                LayerRole::Mlp => self.mlp,
                LayerRole::LmHead => self.lm_head,
                LayerRole::Embedding => self.embed,
                LayerRole::Vision => self.vision,
                _ => None,
            }
        };
        // Правило с форматом меняет формат только тому, что квантуется и по
        // роли (крайний блок не тянет за собой модуляцию); `none` исключает всегда.
        match self.rules.iter().find(|(p, _)| hit(p)) {
            Some((_, None)) => None,
            Some((p, Some(d))) if p.starts_with('+') => Some(*d),
            Some((_, Some(d))) => by_role.map(|_| *d),
            None => by_role,
        }
    }

    /// Строка для ключа кэша и логов: `attn=sq4,mlp=sq4,experts=sq4,lm_head=sq4,requant`.
    pub fn key(&self) -> String {
        let f = |d: Option<DType>| d.map(|d| synaptix_core::precision::dtype_name(d)).unwrap_or_else(|| "-".into());
        let mut k = format!(
            "attn={},mlp={},experts={},lm_head={},embed={},requant={},dense={}",
            f(self.attn),
            f(self.mlp),
            f(self.experts),
            f(self.lm_head),
            f(self.embed),
            self.requant as u8,
            self.quantize_dense as u8
        );
        if let Some(d) = &self.deltas {
            k.push_str(&format!(",lora={:p}:{:?}", Arc::as_ptr(&d.map), d.format));
        }
        if self.vision.is_some() {
            k += &format!(",vision={}", f(self.vision));
        }
        for (p, d) in &self.rules {
            k += &format!(",[{p}]={}", f(*d));
        }
        if !self.components.is_empty() {
            k += &format!(",components={}", self.components.join("+"));
        }
        if let Some(o) = &self.origin {
            k += &format!(",origin={}", o.0.dir().display());
        }
        k
    }
}

/// Где держать перекодированные веса.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Placement {
    /// По свободной RAM: влезает — память, иначе дисковый кэш.
    Auto,
    Memory,
    Disk,
}

#[derive(Debug, Clone)]
pub struct TranscodeReport {
    pub tensors: usize,
    pub bytes_before: u64,
    pub bytes_after: u64,
    /// `memory` | `disk` | `disk-cached` (кэш уже был).
    pub placement: &'static str,
    pub cache_path: Option<PathBuf>,
    pub seconds: f64,
}

/// Прогресс перекодировки: `(готово тензоров, всего, имя текущего)`.
pub type Progress = Arc<dyn Fn(usize, usize, &str) + Send + Sync>;

// ─────────────────────────────────────────────── оверлей

pub(crate) enum Blob {
    Owned(Vec<u8>),
    /// Срез tensors-чанка кэш-бандла (mmap).
    Mapped { bundle: Arc<Bundle>, off: usize, len: usize },
}

impl Blob {
    pub(crate) fn bytes(&self) -> &[u8] {
        match self {
            Blob::Owned(v) => v,
            Blob::Mapped { bundle, off, len } => {
                let all = bundle.tensors_slice().expect("кэш перекодировки: tensors-чанк");
                &all[*off..*off + *len]
            }
        }
    }
}

pub(crate) struct OverlayEntry {
    pub entry: QuantEntry,
    pub packed: Blob,
    pub scales: Blob,
    pub from: String,
}

/// Перекодированные веса поверх источника.
pub struct Overlay {
    pub(crate) entries: BTreeMap<String, OverlayEntry>,
    pub report: TranscodeReport,
}

impl Overlay {
    pub(crate) fn get(&self, name: &str) -> Option<&OverlayEntry> {
        self.entries.get(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(|s| s.as_str())
    }

    /// Формат, в котором вес лежит после перекодировки, и откуда пришёл.
    pub fn format_of(&self, name: &str) -> Option<(String, String)> {
        self.entries.get(name).map(|e| (e.entry.format.clone(), e.from.clone()))
    }
}

// ─────────────────────────────────────────────── заявки на время загрузки

#[derive(Clone)]
pub struct Request {
    pub spec: TranscodeSpec,
    pub device: Device,
    pub placement: Placement,
    pub progress: Option<Progress>,
}

struct Registry {
    requests: HashMap<PathBuf, Request>,
    overlays: HashMap<String, Arc<Overlay>>,
}

fn registry() -> &'static Mutex<Registry> {
    static R: OnceLock<Mutex<Registry>> = OnceLock::new();
    R.get_or_init(|| Mutex::new(Registry { requests: HashMap::new(), overlays: HashMap::new() }))
}

fn canon(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

/// Держит заявку на перекодировку пути, пока жив; при сбросе снимает заявку
/// и отпускает кэш оверлеев этого пути.
pub struct RequestGuard {
    path: PathBuf,
}

impl Drop for RequestGuard {
    fn drop(&mut self) {
        let mut r = registry().lock().unwrap_or_else(|e| e.into_inner());
        r.requests.remove(&self.path);
        let prefix = format!("{}\u{1}", self.path.display());
        r.overlays.retain(|k, _| !k.starts_with(&prefix));
    }
}

/// Поставить заявку: все `SynBundleLoader::open(path)` до сброса guard'а
/// получат оверлей по `spec`.
pub fn request(path: &Path, req: Request) -> RequestGuard {
    let path = canon(path);
    registry().lock().unwrap_or_else(|e| e.into_inner()).requests.insert(path.clone(), req);
    RequestGuard { path }
}

pub(crate) fn request_for(path: &Path) -> Option<Request> {
    let r = registry().lock().unwrap_or_else(|e| e.into_inner());
    if r.requests.is_empty() {
        return None;
    }
    r.requests.get(&canon(path)).cloned()
}

fn overlay_cache_key(path: &Path, spec: &TranscodeSpec) -> String {
    format!("{}\u{1}{}", canon(path).display(), spec.key())
}

// ─────────────────────────────────────────────── инвентарь

/// Тензор источника глазами перекодировщика.
#[derive(Clone)]
struct Item {
    name: String,
    /// `(число матриц, N, K)`.
    dims: (usize, usize, usize),
    shape: Vec<usize>,
    /// Текущий квант-формат (`None` — плотный).
    current: Option<QuantKind>,
    /// Цель: квант-формат или плотный тип (BF16/F16/F32 — у слияния LoRA).
    target: DType,
    /// Добавка LoRA к матрице.
    delta: Option<WeightDelta>,
    /// Оригинал, из которого брать срезы (если он покрывает тензор).
    origin: Option<Origin>,
}

fn is_dense(dt: DType) -> bool {
    matches!(dt, DType::BF16 | DType::F16 | DType::F32)
}

fn target_ok(target: DType, n: usize, k: usize) -> bool {
    match target {
        DType::NVFP4 => n % 64 == 0 && k % 64 == 0,
        DType::MXFP6 | DType::MXFP8 | DType::Sq { .. } => k % 32 == 0,
        DType::Q8Row => n > 0 && k > 0,
        DType::Ggml(synaptix_core::quant::ggml::GgmlType::Q4_0) => k % 32 == 0,
        DType::Ggml(synaptix_core::quant::ggml::GgmlType::Q4K | synaptix_core::quant::ggml::GgmlType::Q5K) => k % 256 == 0,
        DType::Ggml(synaptix_core::quant::ggml::GgmlType::Iq3S128) => k % 128 == 0,
        _ => false,
    }
}

/// Есть ли тензор бандла в оригинале (стопка экспертов — по эксперту 0).
fn origin_covers(o: &super::hf_origin::HfOrigin, name: &str) -> bool {
    if let Some(p) = name.strip_suffix(".experts.gate_up_proj") {
        return o.has(&format!("{p}.experts.0.gate_proj.weight"));
    }
    if let Some(p) = name.strip_suffix(".experts.down_proj") {
        return o.has(&format!("{p}.experts.0.down_proj.weight"));
    }
    o.decodable(name)
}

/// Срез из оригинала в f32 на хосте (`None` — в оригинале его нет).
fn origin_slice(spec_origin: Option<&Origin>, item: &Item, slice: usize) -> Option<Result<Vec<f32>>> {
    let o = spec_origin?;
    let (_, n, k) = item.dims;
    o.0.bundle_slice(&item.name, slice, n, k)
}

fn plan_items(loader: &SynBundleLoader, spec: &TranscodeSpec) -> Vec<Item> {
    let mut out = Vec::new();
    for name in loader.names() {
        if name.ends_with(".qpacked") || name.ends_with(".qscales") {
            continue;
        }
        let delta = spec.deltas.as_ref().and_then(|d| d.map.get(name).map(|w| (w.clone(), d.format)));
        if let (Some(kind), Some(dims)) = (loader.quant_kind(name), loader.quant_dims(name)) {
            if let Some((dw, fmt)) = delta {
                let target = fmt.unwrap_or(kind.dtype());
                if dims.0 == 1 && (is_dense(target) || target_ok(target, dims.1, dims.2)) {
                    out.push(Item { name: name.to_string(), dims, shape: vec![dims.1, dims.2], current: Some(kind), target, delta: Some(dw), origin: None });
                    continue;
                }
            }
            if !spec.requant {
                continue;
            }
            let Some(target) = spec.target_for(name, dims.0) else { continue };
            let from_origin = spec.origin.as_ref().is_some_and(|o| origin_covers(&o.0, name));
            if (target == kind.dtype() && !from_origin) || !target_ok(target, dims.1, dims.2) {
                continue;
            }
            let shape = if dims.0 == 1 { vec![dims.1, dims.2] } else { vec![dims.0, dims.1, dims.2] };
            out.push(Item { name: name.to_string(), dims, shape, current: Some(kind), target, delta: None, origin: None });
            continue;
        }
        if let Some((dw, fmt)) = delta {
            if let Some((shape, dtype)) = loader.dense_shape(name) {
                if let [n, k] = shape.as_slice() {
                    let target = fmt.unwrap_or(dtype);
                    if is_dense(target) || target_ok(target, *n, *k) {
                        out.push(Item { name: name.to_string(), dims: (1, *n, *k), shape: shape.clone(), current: None, target, delta: Some(dw), origin: None });
                        continue;
                    }
                }
            }
        }
        if !spec.quantize_dense {
            continue;
        }
        let Some((shape, dtype)) = loader.dense_shape(name) else { continue };
        if !matches!(dtype, DType::F16 | DType::BF16 | DType::F32) {
            continue;
        }
        let dims = match shape.as_slice() {
            [n, k] => (1usize, *n, *k),
            [e, n, k] => (*e, *n, *k),
            _ => continue,
        };
        let Some(target) = spec.target_for(name, dims.0) else { continue };
        if !target_ok(target, dims.1, dims.2) {
            continue;
        }
        out.push(Item { name: name.to_string(), dims, shape, current: None, target, delta: None, origin: None });
    }
    if let Some(o) = &spec.origin {
        for it in &mut out {
            if it.delta.is_none() && origin_covers(&o.0, &it.name) {
                it.origin = Some(o.clone());
            }
        }
    }
    out
}

/// Матрица среза в плотном виде на `device` (F16; с добавкой LoRA — F32).
fn dense_slice(loader: Option<&SynBundleLoader>, item: &Item, slice: usize, device: Device) -> Result<Tensor> {
    let (slices, n, k) = item.dims;
    let from_origin = match origin_slice(item.origin.as_ref(), item, slice) {
        Some(r) => {
            let v = r?;
            let dt = if item.delta.is_some() { DType::F32 } else { DType::F16 };
            let t = Tensor::from_vec(v, vec![n, k], Device::Cpu)
                .and_then(|t| t.to_device(device))
                .and_then(|t| t.to_dtype(dt))
                .map_err(|e| IoError::Bundle(format!("{}: срез {slice} из оригинала: {e}", item.name)))?;
            if item.delta.is_none() {
                return Ok(t);
            }
            Some(t)
        }
        None => None,
    };
    let dense: Tensor = match (from_origin, item.current) {
        (Some(t), _) => t,
        (None, current) => {
    let loader = loader.ok_or_else(|| IoError::Bundle(format!("{}: среза {slice} нет в оригинале", item.name)))?;
    match current {
        Some(_) => {
            let qw = loader
                .load_quant_expert(&item.name, slice, device)
                .ok_or_else(|| IoError::Bundle(format!("{}: квант-вес пропал из источника", item.name)))??;
            qw.dequantize(DType::F16).map_err(|e| IoError::Bundle(format!("{}: деквант {:?}: {e}", item.name, qw.dtype())))?
        }
        None if !matches!(device, Device::Cpu) && loader.mapped_bytes(&item.name).is_some_and(|(_, dt, _)| is_dense(dt)) => {
            // Срез прямо из отображённого файла — на карту как есть, тип
            // меняется там: прежний путь читал и переводил на хосте всю
            // стопку экспертов на каждый срез.
            let (bytes, dt, _) = loader.mapped_bytes(&item.name).expect("проверено выше");
            let per = bytes.len() / slices;
            let src_dt = if item.delta.is_some() { DType::F32 } else { DType::F16 };
            Tensor::from_raw_slice(&bytes[slice * per..(slice + 1) * per], (n, k), dt, device)
                .and_then(|t| if dt == src_dt { Ok(t) } else { t.to_dtype(src_dt) })
                .map_err(|e| IoError::Bundle(format!("{}: срез {slice} на карту: {e}", item.name)))?
        }
        None => {
            let src_dt = if item.delta.is_some() { DType::F32 } else { DType::F16 };
            let host = loader.load_to(&item.name, Device::Cpu, src_dt)?;
            let t = if slices == 1 { host } else { host.narrow(0, slice, 1).map_err(IoError::Core)? };
            t.to_device(device)
                .and_then(|t| t.contiguous())
                .and_then(|t| t.reshape((n, k)))
                .map_err(|e| IoError::Bundle(format!("{}: срез {slice} на карту: {e}", item.name)))?
        }
    }
        }
    };
    let Some(d) = &item.delta else { return Ok(dense) };
    let add = || -> synaptix_core::error::Result<Tensor> {
        let a = Tensor::from_vec(d.a.clone(), vec![d.r, k], device)?;
        let b = Tensor::from_vec(d.b.clone(), vec![n, d.r], device)?;
        let delta = b.matmul(&a)?.mul_scalar(d.scale)?;
        dense.to_dtype(DType::F32)?.add(&delta)
    };
    add().map_err(|e| IoError::Bundle(format!("{}: добавка LoRA: {e}", item.name)))
}

/// Плотные байты матрицы с добавкой (цель — BF16/F16/F32).
fn dense_bytes(loader: Option<&SynBundleLoader>, item: &Item, device: Device) -> Result<Vec<u8>> {
    dense_slice(loader, item, 0, device)?
        .to_dtype(item.target)
        .and_then(|t| t.to_device(Device::Cpu))
        .and_then(|t| t.contiguous())
        .and_then(|t| t.to_bytes())
        .map_err(IoError::Core)
}

/// Упакованные байты квант-веса на хосте.
fn quant_bytes(q: &QuantWeight, name: &str) -> Result<Vec<u8>> {
    let cpu = q.to_device(Device::Cpu).map_err(IoError::Core)?;
    let p = cpu.packed_arc().ok_or_else(|| IoError::Bundle(format!("{name}: упакованные веса освобождены")))?;
    Ok(p.as_cpu().ok_or_else(|| IoError::Bundle("квант не на хосте".into()))?.as_bytes().to_vec())
}

/// Матрицы переноса ошибки слоя на устройстве и важность столбцов по слою.
struct Transfers {
    /// `t[b]` — `[128, k − 128·(b+1)]` F32; у последнего блока — `None`.
    t: Vec<Option<Tensor>>,
    /// Диагональ матрицы связей (E[x²] по слою) — база поправки на эксперта.
    layer_imp: Vec<f32>,
    /// Диагональные блоки `U_bb` `[128·128]` (хост) — поколоночная
    /// компенсация внутри блока у форматов с поэлементным округлением (NVFP4).
    u: Vec<Vec<f32>>,
}

/// Компенсация ошибки включена (`SYN_QUANT_GPTQ=0` — выключить), и в
/// калибровке есть матрица связей входов `<имя>@gram` с этим `k`.
fn gptq_transfers(name: &str, k: usize, device: Device) -> Result<Option<Arc<Transfers>>> {
    static CACHE: OnceLock<Mutex<HashMap<String, Option<Arc<Transfers>>>>> = OnceLock::new();
    if std::env::var("SYN_QUANT_GPTQ").as_deref() == Ok("0") {
        return Ok(None);
    }
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(v) = cache.lock().unwrap().get(name) {
        return Ok(v.clone());
    }
    let built = match synaptix_core::quant::calib::table_get(&format!("{name}{}", synaptix_core::quant::calib::GRAM_SUFFIX)) {
        Some(h) if h.len() == k * k && k % 128 == 0 => {
            let damp: f64 = std::env::var("SYN_QUANT_GPTQ_DAMP").ok().and_then(|s| s.parse().ok()).unwrap_or(0.01);
            let f = synaptix_core::quant::gptq::block_factors(&h, k, 128, damp).map_err(|e| IoError::Bundle(format!("{name}: {e}")))?;
            let mut dev = Vec::with_capacity(f.transfers.len());
            for (b, m) in f.transfers.into_iter().enumerate() {
                let rest = k - 128 * (b + 1);
                dev.push(if rest == 0 { None } else { Some(Tensor::from_vec(m, vec![128, rest], device).map_err(IoError::Core)?) });
            }
            Some(Arc::new(Transfers { t: dev, layer_imp: (0..k).map(|i| h[i * k + i]).collect(), u: f.diag }))
        }
        _ => None,
    };
    // Один слой за раз: прежние матрицы больше не понадобятся.
    let mut g = cache.lock().unwrap();
    g.clear();
    g.insert(name.to_string(), built.clone());
    Ok(built)
}

/// Общий цикл компенсации ошибки: блок 128 столбцов отдаётся кодировщику
/// `enc(b, блок F32 [n, 128])`, тот сохраняет свои байты и возвращает
/// деквантованный блок; ошибка блока переносится на ещё не закодированные
/// столбцы (`quant::gptq`). `imp` — важность столбцов этой матрицы
/// (эксперта): перенос масштабируется ею относительно общей по слою.
fn gptq_blocks(
    dense: &Tensor,
    imp: Option<&[f32]>,
    tr: &Transfers,
    k: usize,
    mut enc: impl FnMut(usize, &Tensor) -> synaptix_core::error::Result<Tensor>,
) -> synaptix_core::error::Result<()> {
    let device = dense.device();
    // d = sqrt(важность эксперта / важность слоя), в разумных пределах.
    let d: Option<Vec<f32>> = imp.map(|e| e.iter().zip(&tr.layer_imp).map(|(a, b)| if *b > 0.0 && *a > 0.0 { (a / b).sqrt().clamp(0.25, 4.0) } else { 1.0 }).collect());
    let mut rest = dense.to_dtype(DType::F32)?;
    for b in 0..k / 128 {
        let width = k - 128 * b;
        let wb = if width == 128 { rest.clone() } else { rest.narrow(1, 0, 128)?.contiguous()? };
        let deq = enc(b, &wb)?;
        if width == 128 {
            break;
        }
        let next = rest.narrow(1, 128, width - 128)?.contiguous()?;
        rest = match &tr.t[b] {
            None => next,
            Some(t) => {
            let e = wb.sub(&deq)?;
            let e = match &d {
                Some(d) => e.broadcast_mul(&Tensor::from_vec(d[128 * b..128 * (b + 1)].to_vec(), vec![1, 128], device)?)?,
                None => e,
            };
            let upd = e.matmul(t)?;
            let upd = match &d {
                Some(d) => upd.broadcast_div(&Tensor::from_vec(d[128 * (b + 1)..].to_vec(), vec![1, width - 128], device)?)?,
                None => upd,
            };
            next.sub(&upd)?
            }
        };
    }
    Ok(())
}

fn host_packed(q: &QuantWeight) -> synaptix_core::error::Result<(Vec<u8>, Option<Vec<u8>>)> {
    use synaptix_core::error::SynaptixError;
    let cpu = q.to_device(Device::Cpu)?;
    let p = cpu.packed_arc().ok_or(SynaptixError::Unsupported("gptq: упакованные веса освобождены"))?;
    let packed = p.as_cpu().ok_or(SynaptixError::Unsupported("gptq: квант не на хосте"))?.as_bytes().to_vec();
    let scales = match cpu.scales_opt() {
        Some(s) => Some(s.as_cpu().ok_or(SynaptixError::Unsupported("gptq: масштабы не на хосте"))?.as_bytes().to_vec()),
        None => None,
    };
    Ok((packed, scales))
}

/// IQ3_S-128 с компенсацией ошибки: блок кодируется с весами важности
/// столбцов эксперта.
fn gptq_iq3s128(dense: &Tensor, imp: Option<&[f32]>, tr: &Transfers, n: usize, k: usize) -> synaptix_core::error::Result<Vec<u8>> {
    use synaptix_core::quant::ggml::GgmlType;
    let nb = k / 128;
    let bb = GgmlType::Iq3S128.bytes_for(128);
    let mut out = vec![0u8; n * nb * bb];
    gptq_blocks(dense, imp, tr, k, |b, wb| {
        let q = wb.to_dtype(DType::F16)?.quantize_to_ggml(GgmlType::Iq3S128, imp.map(|h| &h[128 * b..128 * (b + 1)]))?;
        let (bytes, _) = host_packed(&q)?;
        for r in 0..n {
            out[(r * nb + b) * bb..(r * nb + b + 1) * bb].copy_from_slice(&bytes[r * bb..(r + 1) * bb]);
        }
        q.dequantize(DType::F16)?.to_dtype(DType::F32)
    })?;
    Ok(out)
}

/// Значение кода E2M1 (знак — старший бит полубайта).
const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Кодировщик NVFP4 участка строк шириной `width` (кратна 16): у каждой
/// группы из 16 значений код масштаба E4M3 выбирается перебором соседей
/// `amax/6` (±2 кода) по минимуму ошибки группы, взвешенной важностью
/// столбцов `wimp`. Без общего масштаба на тензор масштабы весов лежат в
/// субнормальной зоне E4M3 с шагами ×2/×1,5, и округление `amax/6` то
/// обрезает верх группы, то теряет диапазон.
///
/// Перебор — только среди масштабов без обрезки (`6·s ≥ amax`): минимум
/// ошибки весов с обрезкой срезает выбросы, и выход слоя портится сильнее,
/// чем выигрывают мелкие веса (Ornith-1.5-35B-A3B, путь декода, KL к
/// эталону: `amax/6` 0,196; перебор с обрезкой 0,222; без обрезки 0,180;
/// с GPTQ без обрезки 0,162). `SYN_QUANT_NVFP4_CLIP=1` — перебор с обрезкой.
///
/// `u` — диагональный блок `U_bb` `[width·width]`: поколоночный GPTQ —
/// масштаб группы берётся по уже поправленным значениям, ошибка значения
/// переносится на следующие столбцы участка (у эксперта — `U_e = U·D⁻¹`).
/// Строки независимы. Возвращает полубайты `[n, width/2]`, масштабы
/// `[n, width/16]` построчно и деквант `[n, width]`.
fn nvfp4_encode_rows(wb: &[f32], width: usize, u: Option<&[f32]>, d: Option<&[f32]>, wimp: Option<&[f32]>, n: usize, search: bool) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
    use rayon::prelude::*;
    use synaptix_kernels_cpu::quant::encode::encode_e2m1_rtne;
    use synaptix_kernels_cpu::quant::fp8_e4m3::{decode_e4m3, encode_e4m3};
    let ng = width / 16;
    let noclip = nvfp4_noclip();
    let mut packed = vec![0u8; n * width / 2];
    let mut scales = vec![0u8; n * ng];
    let mut deq = vec![0f32; n * width];
    let qv = |v: f32, s: f32| -> (u8, f32) {
        let c = encode_e2m1_rtne(v / s);
        (c, E2M1[(c & 7) as usize] * s * if c & 8 != 0 { -1.0 } else { 1.0 })
    };
    packed
        .par_chunks_mut(width / 2)
        .zip(scales.par_chunks_mut(ng))
        .zip(deq.par_chunks_mut(width))
        .enumerate()
        .for_each(|(r, ((p, s), q))| {
            let mut w = wb[r * width..(r + 1) * width].to_vec();
            let mut codes = vec![0u8; width];
            for g in 0..ng {
                let grp = g * 16..g * 16 + 16;
                let amax = w[grp.clone()].iter().fold(0f32, |m, v| m.max(v.abs()));
                let base = encode_e4m3(if amax > 0.0 { amax / 6.0 } else { 1e-9 });
                let mut sb = base;
                if search && amax > 0.0 {
                    let mut best = f64::MAX;
                    for c in (base as i32 - 2).max(1)..=(base as i32 + 2).min(0x7e) {
                        let sc = decode_e4m3(c as u8);
                        // Без обрезки: крупнейший вес группы должен
                        // представляться (6·s ≥ amax) — выбросы важнее для
                        // выхода слоя, чем их вклад в ошибку весов.
                        if noclip && 6.0 * sc < amax * (1.0 - 1e-6) && c < 0x7e {
                            continue;
                        }
                        let e: f64 = grp.clone().map(|i| {
                            let dv = (w[i] - qv(w[i], sc).1) as f64;
                            dv * dv * wimp.map_or(1.0, |m| m[i] as f64)
                        }).sum();
                        if e < best {
                            best = e;
                            sb = c as u8;
                        }
                    }
                }
                let mut sq = decode_e4m3(sb);
                if sq == 0.0 {
                    sq = 1e-9;
                }
                s[g] = sb;
                for i in grp {
                    let (c, v) = qv(w[i], sq);
                    codes[i] = c;
                    q[i] = v;
                    if let Some(u) = u {
                        let di = d.map_or(1.0, |d| d[i]);
                        let err = (w[i] - v) * di / u[i * width + i];
                        if err != 0.0 {
                            let row = &u[i * width..(i + 1) * width];
                            match d {
                                None => (i + 1..width).for_each(|j| w[j] -= err * row[j]),
                                Some(d) => (i + 1..width).for_each(|j| w[j] -= err * row[j] / d[j]),
                            }
                        }
                    }
                }
            }
            for j in 0..width / 2 {
                p[j] = codes[2 * j] | (codes[2 * j + 1] << 4);
            }
        });
    (packed, scales, deq)
}

/// Выбор масштабов NVFP4 включён (`SYN_QUANT_NVFP4_SEARCH=0` — штатное `amax/6`).
fn nvfp4_search_on() -> bool {
    std::env::var("SYN_QUANT_NVFP4_SEARCH").as_deref() != Ok("0")
}

/// Перебор масштабов только без обрезки (`SYN_QUANT_NVFP4_CLIP=1` — с обрезкой).
fn nvfp4_noclip() -> bool {
    std::env::var("SYN_QUANT_NVFP4_CLIP").as_deref() != Ok("1")
}

/// Кодировщик NVFP4 на карте (бит в бит как CPU-эталон); `SYN_QUANT_NVFP4_CPU=1` — CPU.
fn nvfp4_on_device(device: Device) -> bool {
    !matches!(device, Device::Cpu) && std::env::var("SYN_QUANT_NVFP4_CPU").as_deref() != Ok("1")
}

/// Масштабы `[n, k/16]` построчно → раскладка тайлов 128×4 целой матрицы.
fn nvfp4_tile_scales(rows: &[u8], n: usize, k: usize) -> Vec<u8> {
    use synaptix_kernels_cpu::quant::dequant::nvfp4_scale_index;
    let (sf, ng) = (k.div_ceil(64) * 4, k / 16);
    let mut out = vec![0u8; sf * n.div_ceil(128) * 128];
    for r in 0..n {
        for g in 0..ng {
            out[nvfp4_scale_index(r, g, sf)] = rows[r * ng + g];
        }
    }
    out
}

/// NVFP4 с компенсацией ошибки (GPTQ). Масштаб у NVFP4 свой на каждые 16
/// значений (общего на тензор нет), поэтому блоки 128 столбцов кодируются
/// независимо: байты блока ложатся в строку, его 8 масштабов — в раскладку
/// тайлов целой матрицы. Внутри блока — поколоночная компенсация
/// ([`nvfp4_encode_rows`]), между блоками — перенос на карте ([`gptq_blocks`]).
fn gptq_nvfp4(dense: &Tensor, imp: Option<&[f32]>, tr: &Transfers, n: usize, k: usize) -> synaptix_core::error::Result<(Vec<u8>, Vec<u8>)> {
    let ng = k / 16;
    let mut packed = vec![0u8; n * k / 2];
    let mut srows = vec![0u8; n * ng];
    let device = dense.device();
    let d: Option<Vec<f32>> = imp.map(|e| e.iter().zip(&tr.layer_imp).map(|(a, b)| if *b > 0.0 && *a > 0.0 { (a / b).sqrt().clamp(0.25, 4.0) } else { 1.0 }).collect());
    // Вес ошибки при выборе масштаба: важность столбцов эксперта, иначе слоя.
    let wimp: &[f32] = imp.unwrap_or(&tr.layer_imp);
    let on_dev = nvfp4_on_device(device);
    gptq_blocks(dense, imp, tr, k, |b, wb| {
        let cols = 128 * b..128 * (b + 1);
        let dcols = d.as_deref().map(|d| &d[cols.clone()]);
        let (p, s, q) = if on_dev {
            let a = synaptix_core::backend::Nvfp4EncodeArgs { n, width: 128, u: Some(&tr.u[b]), d: dcols, wimp: Some(&wimp[cols]), search: nvfp4_search_on(), noclip: nvfp4_noclip() };
            synaptix_core::tensor::ops::nvfp4_encode_rows(&wb.contiguous()?, &a)?
        } else {
            let host = wb.to_device(Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
            let (p, s, q) = nvfp4_encode_rows(&host, 128, Some(&tr.u[b]), dcols, Some(&wimp[cols]), n, nvfp4_search_on());
            (p, s, Tensor::from_vec(q, vec![n, 128], device)?)
        };
        for r in 0..n {
            packed[r * k / 2 + b * 64..r * k / 2 + (b + 1) * 64].copy_from_slice(&p[r * 64..(r + 1) * 64]);
            srows[r * ng + b * 8..r * ng + (b + 1) * 8].copy_from_slice(&s[r * 8..(r + 1) * 8]);
        }
        Ok(q)
    })?;
    Ok((packed, nvfp4_tile_scales(&srows, n, k)))
}

/// Байты перекодированного среза: `(packed, scales)`; масштабы пусты у
/// одноблобных форматов. Считается на `device`, возвращается на хосте.
fn transcode_slice(loader: Option<&SynBundleLoader>, item: &Item, slice: usize, device: Device) -> Result<(Vec<u8>, Vec<u8>)> {
    let no_src = || IoError::Bundle(format!("{}: среза {slice} нет в оригинале", item.name));
    let (slices, n, k) = item.dims;
    let q4_0 = item.target == DType::Ggml(synaptix_core::quant::ggml::GgmlType::Q4_0);
    let q4_k = item.target == DType::Ggml(synaptix_core::quant::ggml::GgmlType::Q4K);
    let q5_k = item.target == DType::Ggml(synaptix_core::quant::ggml::GgmlType::Q5K);
    if item.target == DType::Q8Row || q4_0 || q4_k || q5_k {
        let from_origin = origin_slice(item.origin.as_ref(), item, slice).transpose()?;
        let host: Vec<f32> = match (from_origin, item.current) {
            (Some(v), _) => v,
            (None, cur) => match cur {
            Some(_) => {
                let qw = loader
                    .ok_or_else(no_src)?
                    .load_quant_expert(&item.name, slice, device)
                    .ok_or_else(|| IoError::Bundle(format!("{}: квант-вес пропал из источника", item.name)))??;
                qw.dequantize(DType::F16)
                    .and_then(|t| t.to_dtype(DType::F32))
                    .and_then(|t| t.to_device(Device::Cpu))
                    .and_then(|t| t.flatten_all())
                    .and_then(|t| t.to_vec1::<f32>())
                    .map_err(IoError::Core)?
            }
            None => {
                let t = loader.ok_or_else(no_src)?.load_to(&item.name, Device::Cpu, DType::F32)?;
                let t = if slices == 1 { t } else { t.narrow(0, slice, 1).map_err(IoError::Core)? };
                t.contiguous().and_then(|t| t.flatten_all()).and_then(|t| t.to_vec1::<f32>()).map_err(IoError::Core)?
            }
            },
        };
        if q4_0 {
            return Ok((synaptix_core::quant::ggml::quantize_q4_0(&host, n, k), Vec::new()));
        }
        if q4_k || q5_k {
            let h = synaptix_core::quant::calib::table_get(&format!("{}#{slice}", item.name)).or_else(|| synaptix_core::quant::calib::table_get(&item.name));
            let f = if q5_k { synaptix_core::quant::ggml::quantize_q5_k } else { synaptix_core::quant::ggml::quantize_q4_k };
            return Ok((f(&host, n, k, h.as_deref()), Vec::new()));
        }
        let h = synaptix_core::quant::calib::table_get(&format!("{}#{slice}", item.name)).or_else(|| synaptix_core::quant::calib::table_get(&item.name));
        let (packed, scales) = synaptix_core::quant::q8row::quantize(&host, n, k, h.as_deref());
        return Ok((packed, synaptix_core::quant::q8row::scales_to_bytes(&scales)));
    }
    let dense = dense_slice(loader, item, slice, device)?;
    let dense = if dense.dtype() == DType::F16 { dense } else { dense.to_dtype(DType::F16).map_err(IoError::Core)? };
    if let DType::Ggml(ty @ synaptix_core::quant::ggml::GgmlType::Iq3S128) = item.target {
        // Кодировщик на карте (на CPU — эталон, в разы медленнее).
        let h = synaptix_core::quant::calib::table_get(&format!("{}#{slice}", item.name)).or_else(|| synaptix_core::quant::calib::table_get(&item.name));
        let packed = if matches!(device, Device::Cpu) {
            let host = dense.to_dtype(DType::F32).and_then(|t| t.flatten_all()).and_then(|t| t.to_vec1::<f32>()).map_err(IoError::Core)?;
            synaptix_core::quant::ggml::quantize_iq3_s128(&host, n, k, h.as_deref())
        } else {
            match gptq_transfers(&item.name, k, device)? {
                // Связи входов слоя известны — блок за блоком с переносом ошибки.
                Some(tr) => gptq_iq3s128(&dense, h.as_deref(), &tr, n, k).map_err(|e| IoError::Bundle(format!("{}: IQ3_S-128 с компенсацией: {e}", item.name)))?,
                None => {
                    let q = dense.quantize_to_ggml(ty, h.as_deref()).map_err(|e| IoError::Bundle(format!("{}: IQ3_S-128: {e}", item.name)))?;
                    quant_bytes(&q, &item.name)?
                }
            }
        };
        let _ = slices;
        return Ok((packed, Vec::new()));
    }
    if item.target == DType::NVFP4 {
        let h = synaptix_core::quant::calib::table_get(&format!("{}#{slice}", item.name)).or_else(|| synaptix_core::quant::calib::table_get(&item.name));
        let tr = if !matches!(device, Device::Cpu) && k % 128 == 0 { gptq_transfers(&item.name, k, device)? } else { None };
        let out = match tr {
            // Связи входов слоя известны — GPTQ с выбором масштабов.
            Some(tr) => gptq_nvfp4(&dense, h.as_deref(), &tr, n, k).map_err(|e| IoError::Bundle(format!("{}: NVFP4 с компенсацией: {e}", item.name)))?,
            // Иначе — выбор масштабов (с важностью столбцов, если есть).
            None if nvfp4_search_on() => {
                let imp = h.as_deref().filter(|v| v.len() == k);
                let (p, s) = if nvfp4_on_device(device) {
                    let a = synaptix_core::backend::Nvfp4EncodeArgs { n, width: k, u: None, d: None, wimp: imp, search: true, noclip: nvfp4_noclip() };
                    let w = dense.to_dtype(DType::F32).and_then(|t| t.contiguous()).map_err(IoError::Core)?;
                    let (p, s, _) = synaptix_core::tensor::ops::nvfp4_encode_rows(&w, &a).map_err(|e| IoError::Bundle(format!("{}: NVFP4 на карте: {e}", item.name)))?;
                    (p, s)
                } else {
                    let host = dense.to_dtype(DType::F32).and_then(|t| t.to_device(Device::Cpu)).and_then(|t| t.flatten_all()).and_then(|t| t.to_vec1::<f32>()).map_err(IoError::Core)?;
                    let (p, s, _) = nvfp4_encode_rows(&host, k, None, None, imp, n, true);
                    (p, s)
                };
                (p, nvfp4_tile_scales(&s, n, k))
            }
            None => {
                let q = dense.quantize_to(DType::NVFP4).map_err(|e| IoError::Bundle(format!("{}: NVFP4: {e}", item.name)))?;
                let (p, s) = host_packed(&q).map_err(IoError::Core)?;
                (p, s.unwrap_or_default())
            }
        };
        if let Device::Cuda(o) = device {
            let _ = synaptix_core::memory::cuda_pool::hard_trim_all_pools_device(o);
        }
        return Ok(out);
    }
    let q: QuantWeight = dense
        .quantize_to(item.target)
        .map_err(|e| IoError::Bundle(format!("{}: квант в {:?}: {e}", item.name, item.target)))?;
    drop(dense);
    let cpu = q.to_device(Device::Cpu).map_err(IoError::Core)?;
    let packed = cpu
        .packed_arc()
        .ok_or_else(|| IoError::Bundle(format!("{}: упакованные веса освобождены", item.name)))?;
    let packed = packed.as_cpu().ok_or_else(|| IoError::Bundle("квант не на хосте".into()))?.as_bytes().to_vec();
    let scales = match cpu.scales_opt() {
        Some(s) => s.as_cpu().ok_or_else(|| IoError::Bundle("масштабы не на хосте".into()))?.as_bytes().to_vec(),
        None => Vec::new(),
    };
    if let Device::Cuda(o) = device {
        let _ = synaptix_core::memory::cuda_pool::hard_trim_all_pools_device(o);
    }
    Ok((packed, scales))
}

fn entry_for(item: &Item) -> QuantEntry {
    QuantEntry { format: format_key(QuantKind::from_dtype(item.target).expect("формат кванта")), shape: item.shape.clone() }
}

fn bytes_of_items(items: &[Item]) -> (u64, u64) {
    let mut before = 0u64;
    let mut after = 0u64;
    for it in items {
        after += match QuantKind::from_dtype(it.target) {
            Some(kind) => synaptix_bundle::inspect::quantized_bytes(&it.shape, kind).unwrap_or(0),
            None => it.target.bytes_for_numel(it.shape.iter().product::<usize>()) as u64,
        };
        before += match it.current {
            Some(kind) => synaptix_bundle::inspect::quantized_bytes(&it.shape, kind).unwrap_or(0),
            None => it.shape.iter().product::<usize>() as u64 * 2,
        };
    }
    (before, after)
}

/// `MemAvailable` из `/proc/meminfo`.
pub fn mem_available_bytes() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = s.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb * 1024)
}

/// Каталог дискового кэша: `SYN_TRANSCODE_CACHE`, иначе
/// `$XDG_CACHE_HOME/synaptix/transcode`, иначе `~/.cache/synaptix/transcode`.
pub fn cache_dir() -> PathBuf {
    if let Ok(p) = std::env::var("SYN_TRANSCODE_CACHE") {
        return PathBuf::from(p);
    }
    let base = std::env::var("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .ok()
        .or_else(|| std::env::var("HOME").ok().map(|h| PathBuf::from(h).join(".cache")))
        .unwrap_or_else(std::env::temp_dir);
    base.join("synaptix").join("transcode")
}

fn cache_path_for(src: &Path, spec: &TranscodeSpec) -> PathBuf {
    let c = canon(src);
    let meta = std::fs::metadata(&c).ok();
    let mut h = std::collections::hash_map::DefaultHasher::new();
    c.hash(&mut h);
    meta.as_ref().map(|m| m.len()).unwrap_or(0).hash(&mut h);
    meta.and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0)
        .hash(&mut h);
    spec.key().hash(&mut h);
    ENCODER_VERSION.hash(&mut h);
    let stem = c.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
    cache_dir().join(format!("{stem}-{:016x}.syn", h.finish()))
}

/// Поток перекодированных блобов: тензоры считаются по одному в момент
/// записи — RAM на весь объём не нужна.
struct TranscodeStream {
    /// Свой загрузчик: `Box<dyn TensorStream>` обязан быть `'static`.
    loader: SynBundleLoader,
    device: Device,
    plan: Vec<StreamTensor>,
    /// Индекс элемента плана → (индекс item, это `.qscales`).
    items: Vec<(usize, bool)>,
    src: Vec<Item>,
    pending_scales: Option<(usize, Vec<u8>)>,
    progress: Option<Progress>,
    done: usize,
}

impl TranscodeStream {
    fn new(loader: SynBundleLoader, src: Vec<Item>, device: Device, manifest: &QuantManifest, progress: Option<Progress>) -> Self {
        let mut plan = Vec::new();
        let mut items = Vec::new();
        for (i, it) in src.iter().enumerate() {
            let entry = entry_for(it);
            let kind = entry.kind().unwrap();
            let packed_shape = packed_shape(kind, it.dims);
            plan.push(StreamTensor { name: manifest.packed_name(&it.name), dtype: StDtype::U8, shape: packed_shape });
            items.push((i, false));
            if kind.has_scales() {
                let sb = entry.scales_bytes().unwrap_or(0) as usize;
                plan.push(StreamTensor { name: manifest.scales_name(&it.name), dtype: StDtype::U8, shape: vec![sb] });
                items.push((i, true));
            }
        }
        Self { loader, device, plan, items, src, pending_scales: None, progress, done: 0 }
    }
}

/// Форма блоба `.qpacked` (как у упаковщика synthos): NVFP4 — `[.., N, K/2]`,
/// MXFP8 — `[.., N, K]`, одноблобные — `[.., N, row_bytes]`.
fn packed_shape(kind: QuantKind, dims: (usize, usize, usize)) -> Vec<usize> {
    let (slices, n, k) = dims;
    let last = match kind {
        QuantKind::Nvfp4 => k / 2,
        QuantKind::Mxfp6 => k * 3 / 4,
        QuantKind::Mxfp8 => k,
        other => synaptix_core::quant::block_row_bytes(other.dtype(), k).unwrap_or(k),
    };
    if slices == 1 { vec![n, last] } else { vec![slices, n, last] }
}

impl TensorStream for TranscodeStream {
    fn plan(&self) -> &[StreamTensor] {
        &self.plan
    }

    fn write_tensor(&mut self, index: usize, w: &mut dyn std::io::Write) -> synaptix_bundle::Result<()> {
        let (ii, is_scales) = self.items[index];
        let item = &self.src[ii];
        if is_scales {
            let (i, bytes) = self.pending_scales.take().ok_or_else(|| synaptix_bundle::Error::Safetensors(format!("{}: масштабы не посчитаны", item.name)))?;
            if i != ii {
                return Err(synaptix_bundle::Error::Safetensors(format!("{}: масштабы от другого тензора", item.name)));
            }
            return w.write_all(&bytes).map_err(synaptix_bundle::Error::Io);
        }
        if let Some(p) = &self.progress {
            p(self.done, self.src.len(), &item.name);
        }
        let mut scales_all = Vec::new();
        for s in 0..item.dims.0 {
            let (packed, scales) = transcode_slice(Some(&self.loader), item, s, self.device).map_err(|e| synaptix_bundle::Error::Safetensors(e.to_string()))?;
            w.write_all(&packed).map_err(synaptix_bundle::Error::Io)?;
            scales_all.extend_from_slice(&scales);
        }
        self.done += 1;
        if !scales_all.is_empty() {
            self.pending_scales = Some((ii, scales_all));
        }
        Ok(())
    }
}

/// Построить оверлей для `loader` (ещё без оверлея) по спецификации.
///
/// `shared` — оверлей строится по заявке и разделяется всеми открытиями
/// пути до её снятия; явный [`SynBundleLoader::transcode`] реестр не трогает.
pub(crate) fn build_overlay(loader: &SynBundleLoader, src_path: &Path, req: &Request, shared: bool) -> Result<Arc<Overlay>> {
    let key = overlay_cache_key(src_path, &req.spec);
    if shared {
        if let Some(ov) = registry().lock().unwrap_or_else(|e| e.into_inner()).overlays.get(&key) {
            return Ok(ov.clone());
        }
    }
    let t0 = Instant::now();
    let items = plan_items(loader, &req.spec);
    let (bytes_before, bytes_after) = bytes_of_items(&items);
    let mut manifest = QuantManifest::new();
    for it in &items {
        manifest.tensors.insert(it.name.clone(), entry_for(it));
    }
    let placement = match req.placement {
        Placement::Memory => Placement::Memory,
        Placement::Disk => Placement::Disk,
        Placement::Auto => {
            if std::env::var("SYN_TRANSCODE_DISK").as_deref() == Ok("1") {
                Placement::Disk
            } else {
                let avail = mem_available_bytes().unwrap_or(0);
                if bytes_after + RAM_RESERVE_BYTES <= avail { Placement::Memory } else { Placement::Disk }
            }
        }
    };
    tracing::info!(
        "перекодировка {}: {} тензоров, {:.2} → {:.2} ГБ, {:?}, {}",
        src_path.display(),
        items.len(),
        bytes_before as f64 / 1e9,
        bytes_after as f64 / 1e9,
        placement,
        req.spec.key()
    );
    let mut entries = BTreeMap::new();
    let mut placement_str = "memory";
    let mut cache_path = None;
    if items.is_empty() {
        // Нечего перекодировать — пустой оверлей, модель идёт как есть.
    } else if placement == Placement::Memory {
        for (i, it) in items.iter().enumerate() {
            if let Some(p) = &req.progress {
                p(i, items.len(), &it.name);
            }
            let mut packed_all = Vec::new();
            let mut scales_all = Vec::new();
            for s in 0..it.dims.0 {
                let (p, sc) = transcode_slice(Some(loader), it, s, req.device)?;
                packed_all.extend_from_slice(&p);
                scales_all.extend_from_slice(&sc);
            }
            entries.insert(
                it.name.clone(),
                OverlayEntry {
                    entry: entry_for(it),
                    packed: Blob::Owned(packed_all),
                    scales: Blob::Owned(scales_all),
                    from: it.current.map(|k| format_key(k)).unwrap_or_else(|| "dense".into()),
                },
            );
        }
    } else {
        let path = cache_path_for(src_path, &req.spec);
        // Сборка пишет во временный файл и переименовывает: прерванная
        // запись (закрыли приложение, кончился диск) не оставляет под
        // именем кэша обрубок, который потом не открывается.
        let build = || -> Result<()> {
            std::fs::create_dir_all(path.parent().unwrap_or(Path::new("."))).map_err(|e| IoError::Bundle(format!("кэш перекодировки: {e}")))?;
            let bytes = serde_json::to_vec_pretty(&manifest).map_err(|e| IoError::Bundle(e.to_string()))?;
            let own = SynBundleLoader::open_plain(src_path)?;
            let stream = TranscodeStream::new(own, items.clone(), req.device, &manifest, req.progress.clone());
            let id = loader.bundle_id().unwrap_or_else(|| "model".into());
            let tmp = path.with_extension("syn.part");
            let written = BundleBuilder::new(format!("{id}-transcoded"), "1.0.0")
                .arch("transcode-cache")
                .purpose("transcode-cache")
                .require_capability(CAP_QUANT_WEIGHTS)
                .component("main", "")
                .add_tensor_stream("main", Box::new(stream))
                .add_file_bytes(MANIFEST_NAME, bytes, FileTag::Inference)
                .map_err(|e| IoError::Bundle(e.to_string()))?
                .write(&tmp)
                .map_err(|e| IoError::Bundle(format!("кэш перекодировки {}: {e}", tmp.display())));
            if written.is_err() {
                let _ = std::fs::remove_file(&tmp);
            }
            written?;
            std::fs::rename(&tmp, &path).map_err(|e| IoError::Bundle(format!("кэш перекодировки {}: {e}", path.display())))
        };
        let open = || -> Result<BTreeMap<String, OverlayEntry>> {
            let bundle = Arc::new(Bundle::open(&path).map_err(|e| IoError::Bundle(format!("кэш {}: {e}", path.display())))?);
            let all = bundle.tensors_slice().map_err(|e| IoError::Bundle(e.to_string()))?;
            let st = safetensors::SafeTensors::deserialize(all).map_err(|e| IoError::Safetensors(e.to_string()))?;
            let base = all.as_ptr() as usize;
            let locate = |name: &str| -> Result<(usize, usize)> {
                let tv = st.tensor(name).map_err(|e| IoError::Bundle(format!("кэш перекодировки: `{name}`: {e}")))?;
                let d = tv.data();
                Ok((d.as_ptr() as usize - base, d.len()))
            };
            let mut entries = BTreeMap::new();
            for it in &items {
                let entry = entry_for(it);
                let kind = entry.kind().unwrap();
                let (po, pl) = locate(&manifest.packed_name(&it.name))?;
                let (so, sl) = if kind.has_scales() { locate(&manifest.scales_name(&it.name))? } else { (0, 0) };
                entries.insert(
                    it.name.clone(),
                    OverlayEntry {
                        entry,
                        packed: Blob::Mapped { bundle: bundle.clone(), off: po, len: pl },
                        scales: Blob::Mapped { bundle: bundle.clone(), off: so, len: sl },
                        from: it.current.map(|k| format_key(k)).unwrap_or_else(|| "dense".into()),
                    },
                );
            }
            Ok(entries)
        };
        entries = if path.is_file() {
            placement_str = "disk-cached";
            match open() {
                Ok(e) => e,
                Err(e) => {
                    // Битый или чужой кэш (прерванная запись старой версии,
                    // другой манифест) — пересобрать один раз.
                    tracing::warn!("кэш перекодировки {} не открылся ({e}) — пересобираю", path.display());
                    let _ = std::fs::remove_file(&path);
                    placement_str = "disk";
                    build()?;
                    open()?
                }
            }
        } else {
            placement_str = "disk";
            build()?;
            open()?
        };
        cache_path = Some(path);
    }
    let report = TranscodeReport {
        tensors: items.len(),
        bytes_before,
        bytes_after,
        placement: placement_str,
        cache_path,
        seconds: t0.elapsed().as_secs_f64(),
    };
    tracing::info!("перекодировка готова за {:.1} с ({})", report.seconds, report.placement);
    let ov = Arc::new(Overlay { entries, report });
    if shared {
        registry().lock().unwrap_or_else(|e| e.into_inner()).overlays.insert(key, ov.clone());
    }
    Ok(ov)
}

// ─────────────────────────────────────────────── полный бандл

/// Тензоры одного компонента: перекодированные + всё остальное как есть.
struct FullStream {
    /// `__metadata__` источника (конфиг LTX и т. п.) — переносится как есть.
    meta: Option<BTreeMap<String, String>>,
    loader: SynBundleLoader,
    device: Device,
    plan: Vec<StreamTensor>,
    /// На элемент плана: `Pass(name)` — байты источника, `Quant(item, scales)`.
    kinds: Vec<Kind>,
    items: Vec<Item>,
    pending_scales: Option<(usize, Vec<u8>)>,
    progress: Option<Progress>,
    done: usize,
}

enum Kind {
    Pass(String),
    /// Квант источника без перекодировки: срезы блобов как есть.
    PassQuant(String, bool),
    Quant(usize, bool),
    /// Плотная матрица с добавкой LoRA.
    DenseDelta(usize),
}

fn st_dtype_of(dt: DType) -> Option<StDtype> {
    StDtype::from_dtype(dt)
}

impl FullStream {
    fn new(loader: SynBundleLoader, spec: &TranscodeSpec, device: Device, manifest: &mut QuantManifest, progress: Option<Progress>) -> Result<Self> {
        let items = plan_items(&loader, spec);
        let by_name: HashMap<&str, usize> = items.iter().enumerate().map(|(i, it)| (it.name.as_str(), i)).collect();
        let mut plan = Vec::new();
        let mut kinds = Vec::new();
        for name in loader.names() {
            if name.ends_with(".qpacked") || name.ends_with(".qscales") {
                // Блобы источника идут через записи манифеста ниже.
                continue;
            }
            if let Some(&i) = by_name.get(name) {
                let it = &items[i];
                if is_dense(it.target) {
                    let st = st_dtype_of(it.target).ok_or_else(|| IoError::Bundle(format!("{name}: тип {:?}", it.target)))?;
                    plan.push(StreamTensor { name: name.to_string(), dtype: st, shape: it.shape.clone() });
                    kinds.push(Kind::DenseDelta(i));
                    continue;
                }
                let entry = entry_for(it);
                let kind = entry.kind().unwrap();
                manifest.tensors.insert(it.name.clone(), entry.clone());
                plan.push(StreamTensor { name: manifest.packed_name(&it.name), dtype: StDtype::U8, shape: packed_shape(kind, it.dims) });
                kinds.push(Kind::Quant(i, false));
                if kind.has_scales() {
                    plan.push(StreamTensor { name: manifest.scales_name(&it.name), dtype: StDtype::U8, shape: vec![entry.scales_bytes().unwrap_or(0) as usize] });
                    kinds.push(Kind::Quant(i, true));
                }
                continue;
            }
            if let (Some(kind), Some(dims)) = (loader.quant_kind(name), loader.quant_dims(name)) {
                let shape = if dims.0 == 1 { vec![dims.1, dims.2] } else { vec![dims.0, dims.1, dims.2] };
                let entry = QuantEntry { format: format_key(kind), shape };
                manifest.tensors.insert(name.to_string(), entry.clone());
                plan.push(StreamTensor { name: manifest.packed_name(name), dtype: StDtype::U8, shape: packed_shape(kind, dims) });
                kinds.push(Kind::PassQuant(name.to_string(), false));
                if kind.has_scales() {
                    plan.push(StreamTensor { name: manifest.scales_name(name), dtype: StDtype::U8, shape: vec![entry.scales_bytes().unwrap_or(0) as usize] });
                    kinds.push(Kind::PassQuant(name.to_string(), true));
                }
                continue;
            }
            let Some((shape, dtype)) = loader.dense_shape(name) else { continue };
            let Some(st) = st_dtype_of(dtype) else {
                return Err(IoError::Bundle(format!("{name}: тип {dtype:?} писатель не копирует")));
            };
            plan.push(StreamTensor { name: name.to_string(), dtype: st, shape });
            kinds.push(Kind::Pass(name.to_string()));
        }
        Ok(Self { meta: loader.st_metadata(), loader, device, plan, kinds, items, pending_scales: None, progress, done: 0 })
    }
}

impl TensorStream for FullStream {
    fn plan(&self) -> &[StreamTensor] {
        &self.plan
    }

    fn metadata(&self) -> Option<&BTreeMap<String, String>> {
        self.meta.as_ref()
    }

    fn write_tensor(&mut self, index: usize, w: &mut dyn std::io::Write) -> synaptix_bundle::Result<()> {
        let err = |e: IoError| synaptix_bundle::Error::Safetensors(e.to_string());
        match &self.kinds[index] {
            Kind::Pass(name) => {
                let dt = self.plan[index].dtype;
                let want = match dt {
                    StDtype::F32 => DType::F32,
                    StDtype::F16 => DType::F16,
                    StDtype::BF16 => DType::BF16,
                    StDtype::I64 => DType::I64,
                    StDtype::I32 => DType::I32,
                    _ => DType::U8,
                };
                let bytes = self.loader.raw_bytes(name, want).map_err(err)?;
                w.write_all(&bytes).map_err(synaptix_bundle::Error::Io)
            }
            Kind::PassQuant(name, is_scales) => {
                let (packed, scales) = self.loader.quant_blob_slices(name).ok_or_else(|| synaptix_bundle::Error::Safetensors(format!("{name}: блоб кванта пропал")))?.map_err(err)?;
                w.write_all(if *is_scales { scales } else { packed }).map_err(synaptix_bundle::Error::Io)
            }
            Kind::DenseDelta(ii) => {
                let item = &self.items[*ii];
                if let Some(p) = &self.progress {
                    p(self.done, self.items.len(), &item.name);
                }
                let bytes = dense_bytes(Some(&self.loader), item, self.device).map_err(err)?;
                self.done += 1;
                w.write_all(&bytes).map_err(synaptix_bundle::Error::Io)
            }
            Kind::Quant(ii, true) => {
                let item = &self.items[*ii];
                let (i, bytes) = self.pending_scales.take().ok_or_else(|| synaptix_bundle::Error::Safetensors(format!("{}: масштабы не посчитаны", item.name)))?;
                if i != *ii {
                    return Err(synaptix_bundle::Error::Safetensors(format!("{}: масштабы от другого тензора", item.name)));
                }
                w.write_all(&bytes).map_err(synaptix_bundle::Error::Io)
            }
            Kind::Quant(ii, false) => {
                let item = &self.items[*ii];
                if let Some(p) = &self.progress {
                    p(self.done, self.items.len(), &item.name);
                }
                let mut scales_all = Vec::new();
                for s in 0..item.dims.0 {
                    let (packed, scales) = transcode_slice(Some(&self.loader), item, s, self.device).map_err(err)?;
                    w.write_all(&packed).map_err(synaptix_bundle::Error::Io)?;
                    scales_all.extend_from_slice(&scales);
                }
                self.done += 1;
                if !scales_all.is_empty() {
                    self.pending_scales = Some((*ii, scales_all));
                }
                Ok(())
            }
        }
    }
}

/// План перекодировки без записи: `(компонент, имя, текущий формат, цель)`
/// по каждому тензору, который будет перекодирован.
pub fn plan(src: &Path, spec: &TranscodeSpec) -> Result<Vec<(String, String, String, DType)>> {
    let base = SynBundleLoader::open(src)?;
    let comps: Vec<String> = match base.bundle_handle() {
        Some(b) => {
            let c: Vec<String> = b.cdir().entries.iter().filter(|e| e.is_alive() && matches!(e.kind_typed(), synaptix_bundle::ChunkType::Tensors)).filter_map(|e| e.name.strip_prefix("tensors:").map(String::from)).collect();
            if c.is_empty() { vec!["main".into()] } else { c }
        }
        None => vec!["main".into()],
    };
    let mut out = Vec::new();
    for c in comps {
        if !spec.components.is_empty() && !spec.components.contains(&c) {
            continue;
        }
        let l = if base.bundle_handle().is_some() { SynBundleLoader::open_plain(src)?.with_component(c.clone()) } else { SynBundleLoader::open_plain(src)? };
        for it in plan_items(&l, spec) {
            let cur = match it.current {
                Some(k) => synaptix_core::precision::dtype_name(k.dtype()),
                None => l.dense_shape(&it.name).map(|(_, d)| synaptix_core::precision::dtype_name(d)).unwrap_or_default(),
            };
            out.push((c.clone(), it.name.clone(), cur, it.target));
        }
    }
    Ok(out)
}

/// Полный самостоятельный бандл: веса источника (`.syn` или `.gguf`) с
/// перекодированными по `spec` матрицами, остальные тензоры и файлы — как
/// есть. Компоненты `.syn` (`tensors:<имя>`) переносятся все.
pub fn write_bundle(src: &Path, out: &Path, spec: &TranscodeSpec, device: Device, progress: Option<Progress>) -> Result<TranscodeReport> {
    let t0 = Instant::now();
    let base = SynBundleLoader::open(src)?;
    let mut manifest = QuantManifest::new();
    let id = base.bundle_id().unwrap_or_else(|| src.file_stem().and_then(|s| s.to_str()).unwrap_or("model").to_string());
    let (version, arch, purpose, components): (String, String, String, Vec<(String, String)>) = match base.bundle_handle() {
        Some(b) => {
            let m = b.meta();
            let comps: Vec<(String, String)> = b
                .cdir()
                .entries
                .iter()
                .filter(|e| e.is_alive() && matches!(e.kind_typed(), synaptix_bundle::ChunkType::Tensors))
                .filter_map(|e| e.name.strip_prefix("tensors:").map(|c| (c.to_string(), m.components.get(c).cloned().unwrap_or_default())))
                .collect();
            let comps = if comps.is_empty() { vec![("main".to_string(), String::new())] } else { comps };
            (m.version.clone(), m.arch.clone(), m.purpose.clone(), comps)
        }
        None => ("1.0.0".into(), base.read_file("config.json").and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok()).and_then(|v| v.get("model_type").and_then(|s| s.as_str()).map(String::from)).unwrap_or_default(), "text-generation".into(), vec![("main".to_string(), String::new())]),
    };
    let mut builder = BundleBuilder::new(id, version).arch(arch).purpose(purpose).require_capability(CAP_QUANT_WEIGHTS);
    // Каждый поток владеет своим загрузчиком компонента (mmap, дёшево):
    // `Box<dyn TensorStream>` обязан быть `'static`.
    let mut tensors = 0usize;
    let mut before = 0u64;
    let mut after = 0u64;
    let mut streams: Vec<(String, FullStream)> = Vec::new();
    let keep = TranscodeSpec::keep();
    for (c, prefix) in &components {
        let l = if base.bundle_handle().is_some() { SynBundleLoader::open_plain(src)?.with_component(c.clone()) } else { SynBundleLoader::open_plain(src)? };
        let cspec = if spec.components.is_empty() || spec.components.contains(c) { spec } else { &keep };
        let s = FullStream::new(l, cspec, device, &mut manifest, progress.clone())?;
        let (b, a) = bytes_of_items(&s.items);
        tensors += s.items.len();
        before += b;
        after += a;
        builder = builder.component(c.clone(), prefix.clone());
        streams.push((c.clone(), s));
    }
    for (c, s) in streams {
        builder = builder.add_tensor_stream(&c, Box::new(s));
    }
    for name in base.file_names() {
        if name == MANIFEST_NAME {
            continue;
        }
        if let Some(bytes) = base.read_file(&name) {
            builder = builder.add_file_bytes(&name, bytes, FileTag::Inference).map_err(|e| IoError::Bundle(e.to_string()))?;
        }
    }
    let mbytes = serde_json::to_vec_pretty(&manifest).map_err(|e| IoError::Bundle(e.to_string()))?;
    builder = builder.add_file_bytes(MANIFEST_NAME, mbytes, FileTag::Inference).map_err(|e| IoError::Bundle(e.to_string()))?;
    builder.write(out).map_err(|e| IoError::Bundle(format!("{}: {e}", out.display())))?;
    Ok(TranscodeReport { tensors, bytes_before: before, bytes_after: after, placement: "file", cache_path: Some(out.to_path_buf()), seconds: t0.elapsed().as_secs_f64() })
}

// ─────────────────────────────────────────────── прямо из каталога HF

/// Тип safetensors оригинала → тип потока.
fn st_dtype_str(dt: &str) -> Option<StDtype> {
    Some(match dt {
        "F64" => StDtype::F64,
        "F32" => StDtype::F32,
        "F16" => StDtype::F16,
        "BF16" => StDtype::BF16,
        "I64" => StDtype::I64,
        "I32" => StDtype::I32,
        "I16" => StDtype::I16,
        "I8" => StDtype::I8,
        "U8" => StDtype::U8,
        "BOOL" => StDtype::Bool,
        _ => return None,
    })
}

/// Что квантовать из оригинала: по тензору бандла — элемент или `None`
/// (перенести как есть).
fn hf_items(hf: &Arc<super::hf_origin::HfOrigin>, tensors: &[super::hf_origin::HfTensor], spec: &TranscodeSpec) -> Vec<Option<Item>> {
    tensors
        .iter()
        .map(|t| {
            let float = matches!(t.dtype.as_str(), "BF16" | "F16" | "F32") || (t.dtype == "F8_E4M3" && (t.stacked.is_some() || hf.decodable(&t.name)));
            if !float {
                return None;
            }
            let dims = match t.shape.as_slice() {
                [n, k] => (1usize, *n, *k),
                [e, n, k] => (*e, *n, *k),
                _ => return None,
            };
            let delta = spec.deltas.as_ref().and_then(|d| d.map.get(&t.name).map(|w| (w.clone(), d.format)));
            if let Some((dw, fmt)) = delta {
                // Матрица с добавкой LoRA: в формат добавок или в общий; если
                // квант к форме не подходит — плотно в исходном типе.
                if dims.0 == 1 {
                    let target = fmt.or_else(|| spec.target_for(&t.name, dims.0)).unwrap_or(DType::BF16);
                    let target = if is_dense(target) || target_ok(target, dims.1, dims.2) {
                        target
                    } else {
                        match t.dtype.as_str() {
                            "F32" => DType::F32,
                            "F16" => DType::F16,
                            _ => DType::BF16,
                        }
                    };
                    return Some(Item { name: t.name.clone(), dims, shape: t.shape.clone(), current: None, target, delta: Some(dw), origin: Some(Origin(hf.clone())) });
                }
            }
            let target = spec.target_for(&t.name, dims.0)?;
            if is_dense(target) || !target_ok(target, dims.1, dims.2) {
                return None;
            }
            Some(Item { name: t.name.clone(), dims, shape: t.shape.clone(), current: None, target, delta: None, origin: Some(Origin(hf.clone())) })
        })
        .collect()
}

/// Поток компонента бандла прямо из шардов HF: выбранные матрицы кодируются
/// из оригинала (с калибровкой и GPTQ, как у [`write_bundle`]), остальное
/// переносится байтами — без промежуточного плотного `.syn`.
struct HfStream {
    hf: Arc<super::hf_origin::HfOrigin>,
    tensors: Vec<super::hf_origin::HfTensor>,
    device: Device,
    plan: Vec<StreamTensor>,
    kinds: Vec<HfKind>,
    items: Vec<Item>,
    pending_scales: Option<(usize, Vec<u8>)>,
    progress: Option<Progress>,
    done: usize,
}

enum HfKind {
    Pass(usize),
    Quant(usize, bool),
    /// Плотная матрица с добавкой LoRA (квант к форме не подошёл).
    DenseDelta(usize),
}

impl HfStream {
    fn new(hf: Arc<super::hf_origin::HfOrigin>, spec: &TranscodeSpec, device: Device, manifest: &mut QuantManifest, progress: Option<Progress>) -> Result<Self> {
        let tensors = hf.bundle_tensors()?;
        let decided = hf_items(&hf, &tensors, spec);
        let mut plan = Vec::new();
        let mut kinds = Vec::new();
        let mut items = Vec::new();
        for (ti, (t, it)) in tensors.iter().zip(decided).enumerate() {
            match it {
                Some(it) if is_dense(it.target) => {
                    let st = st_dtype_of(it.target).ok_or_else(|| IoError::Bundle(format!("{}: тип {:?}", it.name, it.target)))?;
                    plan.push(StreamTensor { name: it.name.clone(), dtype: st, shape: it.shape.clone() });
                    kinds.push(HfKind::DenseDelta(items.len()));
                    items.push(it);
                }
                Some(it) => {
                    let entry = entry_for(&it);
                    let kind = entry.kind().unwrap();
                    manifest.tensors.insert(it.name.clone(), entry.clone());
                    let i = items.len();
                    plan.push(StreamTensor { name: manifest.packed_name(&it.name), dtype: StDtype::U8, shape: packed_shape(kind, it.dims) });
                    kinds.push(HfKind::Quant(i, false));
                    if kind.has_scales() {
                        plan.push(StreamTensor { name: manifest.scales_name(&it.name), dtype: StDtype::U8, shape: vec![entry.scales_bytes().unwrap_or(0) as usize] });
                        kinds.push(HfKind::Quant(i, true));
                    }
                    items.push(it);
                }
                None => {
                    let dt = super::hf_origin::HfOrigin::pass_dtype(t);
                    let st = st_dtype_str(dt).ok_or_else(|| IoError::Bundle(format!("{}: тип {} писатель не переносит", t.name, t.dtype)))?;
                    plan.push(StreamTensor { name: t.name.clone(), dtype: st, shape: t.shape.clone() });
                    kinds.push(HfKind::Pass(ti));
                }
            }
        }
        Ok(Self { hf, tensors, device, plan, kinds, items, pending_scales: None, progress, done: 0 })
    }
}

impl TensorStream for HfStream {
    fn plan(&self) -> &[StreamTensor] {
        &self.plan
    }

    fn write_tensor(&mut self, index: usize, w: &mut dyn std::io::Write) -> synaptix_bundle::Result<()> {
        let err = |e: IoError| synaptix_bundle::Error::Safetensors(e.to_string());
        match self.kinds[index] {
            HfKind::Pass(ti) => self.hf.write_pass(&self.tensors[ti], w).map_err(err),
            HfKind::DenseDelta(ii) => {
                let item = &self.items[ii];
                if let Some(p) = &self.progress {
                    p(self.done, self.items.len(), &item.name);
                }
                let bytes = dense_bytes(None, item, self.device).map_err(err)?;
                self.done += 1;
                w.write_all(&bytes).map_err(synaptix_bundle::Error::Io)
            }
            HfKind::Quant(ii, true) => {
                let item = &self.items[ii];
                let (i, bytes) = self.pending_scales.take().ok_or_else(|| synaptix_bundle::Error::Safetensors(format!("{}: масштабы не посчитаны", item.name)))?;
                if i != ii {
                    return Err(synaptix_bundle::Error::Safetensors(format!("{}: масштабы от другого тензора", item.name)));
                }
                w.write_all(&bytes).map_err(synaptix_bundle::Error::Io)
            }
            HfKind::Quant(ii, false) => {
                let item = &self.items[ii];
                if let Some(p) = &self.progress {
                    p(self.done, self.items.len(), &item.name);
                }
                let mut scales_all = Vec::new();
                if let Some(rows) = mxfp8_row_chunk(&self.hf, item) {
                    // Огромная таблица: кусками строк (MXFP8 построчный —
                    // байты и масштабы кусков подряд = кодировка целиком).
                    let (_, n, k) = item.dims;
                    for r0 in (0..n).step_by(rows) {
                        let r1 = (r0 + rows).min(n);
                        let v = self.hf.matrix_rows(&item.name, r0, r1).expect("проверено в mxfp8_row_chunk").map_err(err)?;
                        let (packed, scales) = mxfp8_rows(v, r1 - r0, k, self.device)
                            .map_err(|e| err(IoError::Bundle(format!("{}: MXFP8 строк {r0}..{r1}: {e}", item.name))))?;
                        w.write_all(&packed).map_err(synaptix_bundle::Error::Io)?;
                        scales_all.extend_from_slice(&scales);
                        if let Some(p) = &self.progress {
                            p(self.done, self.items.len(), &format!("{} [{r1}/{n}]", item.name));
                        }
                    }
                    self.done += 1;
                    self.pending_scales = Some((ii, scales_all));
                    return Ok(());
                }
                for s in 0..item.dims.0 {
                    let (packed, scales) = transcode_slice(None, item, s, self.device).map_err(err)?;
                    w.write_all(&packed).map_err(synaptix_bundle::Error::Io)?;
                    scales_all.extend_from_slice(&scales);
                }
                self.done += 1;
                if !scales_all.is_empty() {
                    self.pending_scales = Some((ii, scales_all));
                }
                Ok(())
            }
        }
    }
}

/// Двумерная плотная матрица в MXFP8 больше `SYN_QUANT_ROW_CHUNK` элементов
/// (по умолчанию 2^28 — 1 ГиБ f32) кодируется кусками строк: целиком она не
/// влезла бы ни в RAM в f32, ни на карту (engram Hy4-flash — 31,7 ГБ BF16).
/// Возвращает строк в куске.
fn mxfp8_row_chunk(hf: &super::hf_origin::HfOrigin, item: &Item) -> Option<usize> {
    let (slices, n, k) = item.dims;
    let limit = std::env::var("SYN_QUANT_ROW_CHUNK").ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(1 << 28).max(k);
    if slices != 1 || item.target != DType::MXFP8 || item.delta.is_some() || n * k <= limit {
        return None;
    }
    hf.matrix_rows(&item.name, 0, 0)?.ok()?;
    Some((limit / k).max(1))
}

/// Кусок строк в MXFP8 тем же путём, что и обычные матрицы (F16 →
/// `quantize_to`): на карте округление к чётному, как у прочих тензоров бандла.
fn mxfp8_rows(v: Vec<f32>, n: usize, k: usize, device: Device) -> synaptix_core::error::Result<(Vec<u8>, Vec<u8>)> {
    let q = Tensor::from_vec(v, vec![n, k], device)?.to_dtype(DType::F16)?.quantize_to(DType::MXFP8)?;
    let (p, s) = host_packed(&q)?;
    if let Device::Cuda(o) = device {
        let _ = synaptix_core::memory::cuda_pool::hard_trim_all_pools_device(o);
    }
    Ok((p, s.unwrap_or_default()))
}

/// Компоненты плана, к которым применяется `spec` (остальные — как есть).
fn hf_component_spec<'a>(spec: &'a TranscodeSpec, keep: &'a TranscodeSpec, name: &str) -> &'a TranscodeSpec {
    if spec.components.is_empty() || spec.components.iter().any(|c| c == name) { spec } else { keep }
}

/// План перекодировки каталога HF без записи (как [`plan`]).
pub fn plan_hf(src: &synaptix_bundle::PackPlan, spec: &TranscodeSpec) -> Result<Vec<(String, String, String, DType)>> {
    let keep = TranscodeSpec::keep();
    let mut out = Vec::new();
    for c in src.components.iter().filter(|c| c.enabled) {
        let hf = super::hf_origin::HfOrigin::from_files(&c.paths, Some(c.prefix.as_str()))?;
        let tensors = hf.bundle_tensors()?;
        for (t, it) in tensors.iter().zip(hf_items(&hf, &tensors, hf_component_spec(spec, &keep, &c.name))) {
            if let Some(it) = it {
                out.push((c.name.clone(), it.name, t.dtype.to_ascii_lowercase(), it.target));
            }
        }
    }
    Ok(out)
}

/// Полный бандл прямо из каталога HF (план упаковки `pack_plan`): матрицы
/// по `spec` кодируются из оригинала, прочие тензоры и файлы — как у
/// `synaptix convert` (поштучные эксперты — стопками). Промежуточный
/// плотный `.syn` не пишется.
pub fn write_bundle_hf(src: &synaptix_bundle::PackPlan, out: &Path, spec: &TranscodeSpec, device: Device, progress: Option<Progress>) -> Result<TranscodeReport> {
    let t0 = Instant::now();
    let mut builder = BundleBuilder::new(&src.meta.id, &src.meta.version).require_capability(CAP_QUANT_WEIGHTS);
    if !src.meta.arch.is_empty() {
        builder = builder.arch(&src.meta.arch);
    }
    if !src.meta.purpose.is_empty() {
        builder = builder.purpose(&src.meta.purpose);
    }
    let keep = TranscodeSpec::keep();
    let mut manifest = QuantManifest::new();
    let (mut tensors, mut before, mut after) = (0usize, 0u64, 0u64);
    let mut streams = Vec::new();
    for c in src.components.iter().filter(|c| c.enabled) {
        if c.paths.is_empty() {
            return Err(IoError::Bundle(format!("компонент `{}`: нет шардов", c.name)));
        }
        if !c.prefix.is_empty() {
            builder = builder.component(&c.name, &c.prefix);
        }
        let hf = super::hf_origin::HfOrigin::from_files(&c.paths, Some(c.prefix.as_str()))?;
        let s = HfStream::new(hf, hf_component_spec(spec, &keep, &c.name), device, &mut manifest, progress.clone())?;
        let (b, a) = bytes_of_items(&s.items);
        tensors += s.items.len();
        before += b;
        after += a;
        streams.push((c.name.clone(), s));
    }
    if streams.is_empty() {
        return Err(IoError::Bundle("в плане нет включённых компонентов".into()));
    }
    for (c, s) in streams {
        builder = builder.add_tensor_stream(&c, Box::new(s));
    }
    for f in src.aux.iter().filter(|f| f.enabled && f.rel != MANIFEST_NAME) {
        builder = builder.add_file_path(&f.rel, &f.path, f.tag).map_err(|e| IoError::Bundle(e.to_string()))?;
    }
    let mbytes = serde_json::to_vec_pretty(&manifest).map_err(|e| IoError::Bundle(e.to_string()))?;
    builder = builder.add_file_bytes(MANIFEST_NAME, mbytes, FileTag::Inference).map_err(|e| IoError::Bundle(e.to_string()))?;
    builder.write(out).map_err(|e| IoError::Bundle(format!("{}: {e}", out.display())))?;
    Ok(TranscodeReport { tensors, bytes_before: before, bytes_after: after, placement: "file", cache_path: Some(out.to_path_buf()), seconds: t0.elapsed().as_secs_f64() })
}

#[cfg(test)]
mod row_chunk_tests {
    use super::*;

    /// Таблица MXFP8 кусками строк из оригинала = та же таблица целиком,
    /// и совпадает с обычным путём `quantize_to(MXFP8)` (раскладка масштабов
    /// построчная, без свизла).
    #[test]
    fn mxfp8_row_chunks_match_whole() {
        synaptix_kernels_cpu::ensure_registered();
        let (n, k) = (97usize, 96usize);
        let w: Vec<f32> = (0..n * k).map(|i| half::bf16::from_f32(((i * 7919 % 1013) as f32 - 506.0) * 1e-3 * if i % 41 == 0 { 30.0 } else { 1.0 }).to_f32()).collect();
        let bytes: Vec<u8> = w.iter().flat_map(|v| half::bf16::from_f32(*v).to_le_bytes()).collect();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.safetensors");
        let view = safetensors::tensor::TensorView::new(safetensors::tensor::Dtype::BF16, vec![n, k], &bytes).unwrap();
        safetensors::serialize_to_file(vec![("engram.embedding.weight".to_string(), view)], None, &path).unwrap();
        let hf = super::super::hf_origin::HfOrigin::from_files(&[path], None).unwrap();
        let item = Item { name: "engram.embedding.weight".into(), dims: (1, n, k), shape: vec![n, k], current: None, target: DType::MXFP8, delta: None, origin: None };
        std::env::set_var("SYN_QUANT_ROW_CHUNK", (40 * k).to_string());
        let rows = mxfp8_row_chunk(&hf, &item).expect("таблица больше порога");
        std::env::remove_var("SYN_QUANT_ROW_CHUNK");
        assert_eq!(rows, 40);
        // Значения BF16 этого диапазона в F16 точны — куски = обычный путь целиком.
        synaptix_kernels_cuda::ensure_registered();
        for dev in [Device::Cpu, Device::Cuda(0)] {
            let (mut p, mut s) = (Vec::new(), Vec::new());
            for r0 in (0..n).step_by(rows) {
                let r1 = (r0 + rows).min(n);
                let (pc, sc) = mxfp8_rows(hf.matrix_rows(&item.name, r0, r1).unwrap().unwrap(), r1 - r0, k, dev).unwrap();
                p.extend(pc);
                s.extend(sc);
            }
            let q = Tensor::from_vec(w.clone(), vec![n, k], dev).and_then(|t| t.to_dtype(DType::F16)).and_then(|t| t.quantize_to(DType::MXFP8)).unwrap();
            let (pq, sq) = host_packed(&q).unwrap();
            assert_eq!(p, pq, "байты кусков ≠ целиком ({dev:?})");
            assert_eq!(s, sq.unwrap_or_default(), "масштабы кусков ≠ целиком ({dev:?})");
        }
    }
}

#[cfg(test)]
mod gptq_nvfp4_tests {
    use super::*;

    fn rnd(seed: u64, n: usize) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
            })
            .collect()
    }

    /// Кодировщик на карте = CPU-эталон бит в бит: перебор масштабов с
    /// важностью (без GPTQ, широкая строка с хвостом участка), GPTQ-блок 128
    /// с поправкой эксперта и без неё, перебор с обрезкой и `amax/6`.
    #[test]
    fn nvfp4_encode_device_matches_cpu() {
        synaptix_kernels_cpu::ensure_registered();
        synaptix_kernels_cuda::ensure_registered();
        let dev = Device::Cuda(0);
        let run = |w: &[f32], n: usize, width: usize, u: Option<&[f32]>, d: Option<&[f32]>, m: Option<&[f32]>, search: bool, noclip: bool| {
            std::env::set_var("SYN_QUANT_NVFP4_CLIP", if noclip { "0" } else { "1" });
            let (pc, sc, qc) = nvfp4_encode_rows(w, width, u, d, m, n, search);
            let t = Tensor::from_vec(w.to_vec(), vec![n, width], dev).unwrap();
            let a = synaptix_core::backend::Nvfp4EncodeArgs { n, width, u, d, wimp: m, search, noclip };
            let (pg, sg, qg) = synaptix_core::tensor::ops::nvfp4_encode_rows(&t, &a).unwrap();
            let qg = qg.to_device(Device::Cpu).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
            assert_eq!(sc, sg, "масштабы (width {width}, u {}, d {}, search {search}, noclip {noclip})", u.is_some(), d.is_some());
            assert_eq!(pc, pg, "полубайты");
            assert!(qc.iter().zip(&qg).all(|(a, b)| a.to_bits() == b.to_bits()), "деквант");
        };
        // Широкая строка: 336 = 2·128 + 80 (хвост участка), веса с выбросами.
        let (n, k) = (96usize, 336usize);
        let w: Vec<f32> = rnd(3, n * k).iter().enumerate().map(|(i, v)| v * 0.05 * if i % 37 == 0 { 9.0 } else { 1.0 }).collect();
        let m: Vec<f32> = rnd(5, k).iter().map(|v| v.abs() * 4.0 + 0.1).collect();
        run(&w, n, k, None, None, Some(&m), true, true);
        run(&w, n, k, None, None, None, true, false);
        run(&w, n, k, None, None, None, false, true);
        // GPTQ-блок 128 по реальной матрице связей.
        let (n, k, rows) = (64usize, 128usize, 512usize);
        let x = rnd(17, rows * k);
        let mut h = vec![0f32; k * k];
        for r in 0..rows {
            let xr = &x[r * k..(r + 1) * k];
            for i in 0..k {
                for j in 0..k {
                    h[i * k + j] += xr[i] * xr[j] * (1.0 + (i % 7) as f32) / rows as f32;
                }
            }
        }
        let f = synaptix_core::quant::gptq::block_factors(&h, k, 128, 0.01).unwrap();
        let u = &f.diag[0];
        let w: Vec<f32> = rnd(23, n * k).iter().map(|v| v * 0.03).collect();
        let d: Vec<f32> = rnd(29, k).iter().map(|v| 0.5 + v.abs() * 2.0).collect();
        let m: Vec<f32> = (0..k).map(|i| h[i * k + i]).collect();
        run(&w, n, k, Some(u), None, Some(&m), true, true);
        run(&w, n, k, Some(u), Some(&d), Some(&m), true, true);
        run(&w, n, k, Some(u), Some(&d), Some(&m), false, true);
        std::env::remove_var("SYN_QUANT_NVFP4_CLIP");
    }

    /// (1) Без перебора и компенсации кодировщик = CPU-эталон байт в байт.
    /// (2) Перебор масштабов уменьшает ошибку весов. (3) GPTQ по реальной
    /// матрице связей уменьшает ошибку выхода `‖(W − Q)·X‖` сильнее перебора.
    #[test]
    fn gptq_nvfp4_blocks_and_error() {
        synaptix_kernels_cpu::ensure_registered();
        synaptix_kernels_cuda::ensure_registered();
        let dev = Device::Cuda(0);
        let (n, k, rows) = (192usize, 512usize, 2048usize);
        // Веса масштаба настоящих экспертов (|w| ~ 0,01–0,1): масштабы в субнормальной зоне E4M3.
        let wh: Vec<f32> = rnd(7, n * k).iter().map(|v| half::f16::from_f32(v * 0.05).to_f32()).collect();
        let w = Tensor::from_vec(wh.clone(), vec![n, k], dev).unwrap().to_dtype(DType::F16).unwrap();
        let z = rnd(11, rows * k);
        let mut x = vec![0f32; rows * k];
        for r in 0..rows {
            for c in 0..k {
                let prev = if c > 0 { x[r * k + c - 1] } else { 0.0 };
                x[r * k + c] = 0.7 * prev + z[r * k + c] * (1.0 + 3.0 * ((c * 37 % 11) as f32 / 11.0));
            }
        }
        let mut h = vec![0f32; k * k];
        for r in 0..rows {
            let xr = &x[r * k..(r + 1) * k];
            for i in 0..k {
                for j in 0..k {
                    h[i * k + j] += xr[i] * xr[j] / rows as f32;
                }
            }
        }
        // 1) Эталон.
        let (p0, s0, q0) = nvfp4_encode_rows(&wh, k, None, None, None, n, false);
        let (pr, sr) = synaptix_kernels_cpu::quant::encode::quantize_nvfp4_rows(&wh, n, k).unwrap();
        assert_eq!(p0, pr, "packed");
        assert_eq!(nvfp4_tile_scales(&s0, n, k), sr, "scales");
        // 2) Перебор.
        let (_, _, q1) = nvfp4_encode_rows(&wh, k, None, None, None, n, true);
        let werr = |q: &[f32]| -> f64 { wh.iter().zip(q).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>() };
        eprintln!("ошибка весов: amax/6 {:.4e}, перебор {:.4e}", werr(&q0), werr(&q1));
        assert!(werr(&q1) < werr(&q0) * 0.9);
        // 3) GPTQ.
        let f = synaptix_core::quant::gptq::block_factors(&h, k, 128, 0.01).unwrap();
        let tr = Transfers {
            u: f.diag,
            t: f.transfers.into_iter().enumerate().map(|(b, m)| { let rest = k - 128 * (b + 1); (rest > 0).then(|| Tensor::from_vec(m, vec![128, rest], dev).unwrap()) }).collect(),
            layer_imp: (0..k).map(|i| h[i * k + i]).collect(),
        };
        let (pg, sg) = gptq_nvfp4(&w, None, &tr, n, k).unwrap();
        let qg = {
            use synaptix_core::tensor::storage::{CpuBuf, Storage};
            let q = QuantWeight::new(Arc::new(Storage::Cpu(CpuBuf::from_vec(pg))), Arc::new(Storage::Cpu(CpuBuf::from_vec(sg))), DType::NVFP4, n, k).unwrap();
            q.dequantize(DType::F16).unwrap().to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap()
        };
        let out_err = |q: &[f32]| -> f64 {
            let mut e = 0f64;
            for r in (0..rows).step_by(4) {
                let xr = &x[r * k..(r + 1) * k];
                for o in 0..n {
                    let d: f64 = (0..k).map(|c| ((wh[o * k + c] - q[o * k + c]) * xr[c]) as f64).sum();
                    e += d * d;
                }
            }
            e
        };
        let (e0, e1, eg) = (out_err(&q0), out_err(&q1), out_err(&qg));
        eprintln!("ошибка выхода: amax/6 {e0:.4e}, перебор {e1:.4e} ({:.0}%), GPTQ {eg:.4e} ({:.0}%)", 100.0 * e1 / e0, 100.0 * eg / e0);
        assert!(eg < e1 * 0.9, "GPTQ {eg} не лучше перебора {e1}");
    }
}
