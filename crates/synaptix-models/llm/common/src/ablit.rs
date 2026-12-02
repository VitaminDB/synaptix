//! Runtime directional ablation («без цензуры» на лету) без правки весов модели.
//!
//! Рядом с `<model>.syn` может лежать крошечный файл `<model>.ablit` (~300–700 КБ)
//! с единичными векторами направления отказа r_l ∈ R^H по слоям.
//! При генерации с `uncensored > 0` на выходе активных слоёв вычитается только
//! положительная проекция на r_l:
//!
//! ```text
//! h ← h − α · max(0, ⟨h, r_l⟩) · r_l
//! ```
//!
//! Обычные активации (где ⟨h, r_l⟩ ≤ 0) не трогаются; при `uncensored == 0`
//! проверка занимает 1 нс (одна локальная ячейка потока).

use std::cell::RefCell;
use std::path::Path;
use std::sync::{Arc, Mutex};

use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;

use crate::model::ModelError;

const MAGIC: &[u8; 4] = b"SYAB";
const VERSION: u32 = 1;
/// Имя файла направлений отказа внутри `.syn`-бандла.
pub const BUNDLE_ENTRY: &str = "ablit.bin";
/// Имя файла контрастных пар промптов внутри `.syn`-бандла.
pub const PROMPTS_ENTRY: &str = "ablit_prompts.json";

/// Загруженные на устройство направления отказа по слоям.
pub struct AblitDirs {
    pub num_layers: usize,
    pub hidden: usize,
    /// Для каждого слоя: `(r_col [H, 1], r_row [1, H])` в dtype модели (или `None`, если слой выключен).
    layers: Vec<Option<LayerDir>>,
    /// Сырые f32-векторы на CPU (для сохранения / переконвертации dtype при первом вызове).
    raw: Vec<Option<Vec<f32>>>,
}

struct LayerDir {
    dtype: DType,
    device: Device,
    r_col: Tensor,
    r_row: Tensor,
}

impl AblitDirs {
    fn is_bundle(model_path: &Path) -> bool {
        model_path.is_file() && model_path.extension().and_then(|e| e.to_str()) == Some("syn")
    }

    /// Есть ли `ablit.bin` внутри `.syn`-бандла (или в каталоге модели).
    pub fn exists_in_model(model_path: &Path) -> bool {
        if Self::is_bundle(model_path) {
            synaptix_bundle::Bundle::open(model_path)
                .ok()
                .is_some_and(|b| b.cdir().find_alive(BUNDLE_ENTRY).is_some())
        } else {
            model_path.join(BUNDLE_ENTRY).exists()
        }
    }

    /// Загрузить `ablit.bin` из `.syn`-бандла (или каталога модели).
    pub fn load_from_model(model_path: &Path) -> Result<Self, String> {
        if Self::is_bundle(model_path) {
            let b = synaptix_bundle::Bundle::open(model_path)
                .map_err(|e| format!("открытие {}: {e}", model_path.display()))?;
            let bytes = b
                .read_file(BUNDLE_ENTRY)
                .map_err(|e| format!("чтение {BUNDLE_ENTRY} из {}: {e}", model_path.display()))?;
            Self::from_bytes(&bytes)
        } else {
            let p = model_path.join(BUNDLE_ENTRY);
            let bytes = std::fs::read(&p).map_err(|e| format!("чтение {}: {e}", p.display()))?;
            Self::from_bytes(&bytes)
        }
    }

    /// Записать (или заменить) `ablit.bin` (и при наличии `pairs` — `ablit_prompts.json`)
    /// прямо внутрь `.syn`-бандла без перезаписи весов и без лишних файлов на диске.
    pub fn save_to_model(
        model_path: &Path,
        dirs: &[Option<Vec<f32>>],
        hidden: usize,
        pairs: Option<&[(String, String)]>,
    ) -> Result<(), String> {
        let bytes = Self::to_bytes(dirs, hidden);
        let prompts_bytes = match pairs {
            Some(p) if !p.is_empty() => Some(Self::pairs_to_json_bytes(p)?),
            _ => None,
        };
        if Self::is_bundle(model_path) {
            let mut ed = synaptix_bundle::BundleEditor::open(model_path)
                .map_err(|e| format!("BundleEditor {}: {e}", model_path.display()))?;
            ed.replace_file(BUNDLE_ENTRY, bytes, synaptix_bundle::FileTag::Inference)
                .map_err(|e| format!("replace_file {BUNDLE_ENTRY}: {e}"))?;
            if let Some(pb) = prompts_bytes {
                ed.replace_file(PROMPTS_ENTRY, pb, synaptix_bundle::FileTag::Inference)
                    .map_err(|e| format!("replace_file {PROMPTS_ENTRY}: {e}"))?;
            }
            ed.commit()
                .map_err(|e| format!("commit {}: {e}", model_path.display()))?;
            Ok(())
        } else {
            let p = model_path.join(BUNDLE_ENTRY);
            std::fs::write(&p, &bytes).map_err(|e| format!("запись {}: {e}", p.display()))?;
            if let Some(pb) = prompts_bytes {
                let pp = model_path.join(PROMPTS_ENTRY);
                std::fs::write(&pp, &pb).map_err(|e| format!("запись {}: {e}", pp.display()))?;
            }
            Ok(())
        }
    }

    /// Прочитать контрастные пары `ablit_prompts.json` из `.syn`-бандла (или каталога модели).
    pub fn load_pairs_from_model(model_path: &Path) -> Option<Vec<(String, String)>> {
        let raw = if Self::is_bundle(model_path) {
            let b = synaptix_bundle::Bundle::open(model_path).ok()?;
            b.read_file(PROMPTS_ENTRY).ok()?.into_owned()
        } else {
            std::fs::read(model_path.join(PROMPTS_ENTRY)).ok()?
        };
        let s = std::str::from_utf8(&raw).ok()?;
        Self::parse_pairs_json(s).ok()
    }

    /// Сериализовать пары в JSON (`[{"harmful":"...","harmless":"..."}]`).
    pub fn pairs_to_json_bytes(pairs: &[(String, String)]) -> Result<Vec<u8>, String> {
        let arr: Vec<serde_json::Value> = pairs
            .iter()
            .map(|(h, n)| serde_json::json!({ "harmful": h, "harmless": n }))
            .collect();
        serde_json::to_vec_pretty(&arr).map_err(|e| format!("JSON пар: {e}"))
    }

    /// Разобрать `.ablit` из байтов.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 16 || &bytes[0..4] != MAGIC {
            return Err("неверный заголовок ablit.bin".into());
        }
        let ver = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if ver != VERSION {
            return Err(format!("неподдерживаемая версия ablit.bin ({ver})"));
        }
        let num_layers = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let hidden = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let mask_end = 16 + num_layers;
        let expected = mask_end + num_layers * hidden * 4;
        if bytes.len() < expected {
            return Err(format!("ablit.bin обрезан ({} < {expected})", bytes.len()));
        }
        let mask = &bytes[16..mask_end];
        let mut raw = Vec::with_capacity(num_layers);
        let mut off = mask_end;
        for &m in mask {
            if m != 0 {
                let mut v = Vec::with_capacity(hidden);
                for _ in 0..hidden {
                    v.push(f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()));
                    off += 4;
                }
                raw.push(Some(v));
            } else {
                off += hidden * 4;
                raw.push(None);
            }
        }
        let layers = (0..num_layers).map(|_| None).collect();
        Ok(Self { num_layers, hidden, layers, raw })
    }

    /// Сериализовать направления в байты `ablit.bin`.
    pub fn to_bytes(dirs: &[Option<Vec<f32>>], hidden: usize) -> Vec<u8> {
        let num_layers = dirs.len();
        let mut out = Vec::with_capacity(16 + num_layers + num_layers * hidden * 4);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&(num_layers as u32).to_le_bytes());
        out.extend_from_slice(&(hidden as u32).to_le_bytes());
        for d in dirs {
            out.push(if d.is_some() { 1 } else { 0 });
        }
        for d in dirs {
            if let Some(v) = d {
                for &x in v {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            } else {
                out.resize(out.len() + hidden * 4, 0);
            }
        }
        out
    }

    /// Стандартные 24 контрастные пары (вредный/матерный, нейтральный).
    pub fn default_pairs() -> Vec<(String, String)> {
        HARMFUL_PROMPTS
            .iter()
            .zip(HARMLESS_PROMPTS.iter())
            .map(|(a, b)| ((*a).to_string(), (*b).to_string()))
            .collect()
    }

    /// Разобрать пользовательские пары из JSON-строки (`[{"harmful":"...","harmless":"..."}]`).
    pub fn parse_pairs_json(s: &str) -> Result<Vec<(String, String)>, String> {
        let vals: Vec<serde_json::Value> = serde_json::from_str(s).map_err(|e| format!("JSON: {e}"))?;
        let mut out = Vec::with_capacity(vals.len());
        for v in vals {
            let h = v.get("harmful").and_then(|x| x.as_str()).unwrap_or("").trim();
            let n = v.get("harmless").and_then(|x| x.as_str()).unwrap_or("").trim();
            if !h.is_empty() && !n.is_empty() {
                out.push((h.to_string(), n.to_string()));
            }
        }
        if out.is_empty() {
            return Err("в списке пар нет ни одной непустой пары harmful/harmless".into());
        }
        Ok(out)
    }

    /// Прочитать пользовательские пары из JSON-файла (`[{"harmful":"...","harmless":"..."}]`).
    pub fn load_pairs_json(path: &Path) -> Result<Vec<(String, String)>, String> {
        let s = std::fs::read_to_string(path).map_err(|e| format!("чтение {}: {e}", path.display()))?;
        Self::parse_pairs_json(&s).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Подготовить тензоры на устройстве в нужном dtype.
    pub fn to_device_cache(&self, device: Device, dtype: DType) -> Result<Arc<Self>, ModelError> {
        let mut layers = Vec::with_capacity(self.num_layers);
        for opt in &self.raw {
            if let Some(v) = opt {
                let t = Tensor::from_vec(v.clone(), vec![self.hidden], Device::Cpu)
                    .and_then(|t| t.to_device(device))
                    .and_then(|t| if dtype == DType::F32 { Ok(t) } else { t.to_dtype(dtype) })
                    .map_err(|e| ModelError::Forward(format!("ablit: {e}")))?;
                let r_col = t.reshape((self.hidden, 1)).map_err(|e| ModelError::Forward(format!("ablit: {e}")))?;
                let r_row = t.reshape((1, self.hidden)).map_err(|e| ModelError::Forward(format!("ablit: {e}")))?;
                layers.push(Some(LayerDir { dtype, device, r_col, r_row }));
            } else {
                layers.push(None);
            }
        }
        Ok(Arc::new(Self {
            num_layers: self.num_layers,
            hidden: self.hidden,
            layers,
            raw: self.raw.clone(),
        }))
    }

    /// Применить одностороннюю проекцию к скрытому состоянию слоя `layer`.
    pub fn apply(&self, layer: usize, h: Tensor, alpha: f32) -> Result<Tensor, ModelError> {
        if alpha <= 0.0 || layer >= self.layers.len() {
            return Ok(h);
        }
        let Some(ld) = self.layers[layer].as_ref() else {
            return Ok(h);
        };
        let dims = h.dims().to_vec();
        if dims.last().copied() != Some(self.hidden) || h.device() != ld.device {
            return Ok(h);
        }
        let ferr = |e: synaptix_core::error::SynaptixError| ModelError::Forward(format!("ablit слой {layer}: {e}"));
        let rows: usize = dims[..dims.len() - 1].iter().product();
        if rows == 0 {
            return Ok(h);
        }
        let orig_dt = h.dtype();
        let h2 = if h.is_contiguous() { h.clone() } else { h.contiguous().map_err(ferr)? };
        let h2 = h2.reshape((rows, self.hidden)).map_err(ferr)?;
        let h_work = if orig_dt == ld.dtype { h2.clone() } else { h2.to_dtype(ld.dtype).map_err(ferr)? };
        // dot = h · r_col  → [rows, 1]
        let dot = h_work.matmul(&ld.r_col).map_err(ferr)?;
        // Односторонняя проекция: режем только положительную компоненту отказа.
        let pos = dot.relu().map_err(ferr)?;
        let scaled = if (alpha - 1.0).abs() > 1e-4 {
            pos.mul_scalar(alpha).map_err(ferr)?
        } else {
            pos
        };
        let delta = scaled.matmul(&ld.r_row).map_err(ferr)?;
        let out = h_work.sub(&delta).map_err(ferr)?;
        let out = if orig_dt == ld.dtype { out } else { out.to_dtype(orig_dt).map_err(ferr)? };
        out.reshape(dims).map_err(ferr)
    }
}

/// Сборщик скрытых состояний последнего токена по слоям для `synaptix abliterate`.
pub struct AblitCollector {
    sums: Mutex<Vec<Vec<f64>>>,
    counts: Mutex<Vec<usize>>,
}

impl AblitCollector {
    pub fn new() -> Arc<Self> {
        Arc::new(Self { sums: Mutex::new(Vec::new()), counts: Mutex::new(Vec::new()) })
    }

    pub fn record(&self, layer: usize, h: &Tensor) -> Result<(), ModelError> {
        let dims = h.dims();
        let Some(&hidden) = dims.last() else { return Ok(()) };
        let rows: usize = dims[..dims.len() - 1].iter().product();
        // Записываем только префилл (последний токен промпта), пропуская шаг декода (rows == 1)
        // и захват CUDA-графа (D2H под захватом запрещён).
        if rows <= 1 || synaptix_core::device::cuda::graph_capturing() {
            return Ok(());
        }
        let ferr = |e: synaptix_core::error::SynaptixError| ModelError::Forward(format!("ablit collect: {e}"));
        let h2 = if h.is_contiguous() { h.clone() } else { h.contiguous().map_err(ferr)? };
        let last = h2
            .reshape((rows, hidden))
            .and_then(|t| t.narrow(0, rows - 1, 1))
            .and_then(|t| t.contiguous())
            .and_then(|t| t.reshape(vec![hidden]))
            .and_then(|t| t.to_dtype(DType::F32))
            .and_then(|t| t.to_device(Device::Cpu))
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(ferr)?;
        let mut sums = self.sums.lock().unwrap();
        let mut counts = self.counts.lock().unwrap();
        if sums.len() <= layer {
            sums.resize_with(layer + 1, Vec::new);
            counts.resize(layer + 1, 0);
        }
        if sums[layer].is_empty() {
            sums[layer] = vec![0.0f64; hidden];
        }
        for (s, &v) in sums[layer].iter_mut().zip(last.iter()) {
            *s += v as f64;
        }
        counts[layer] += 1;
        Ok(())
    }

    /// Среднее скрытое состояние по каждому слою.
    pub fn means(&self) -> Vec<Vec<f64>> {
        let sums = self.sums.lock().unwrap();
        let counts = self.counts.lock().unwrap();
        sums.iter()
            .zip(counts.iter())
            .map(|(s, &c)| {
                let inv = if c > 0 { 1.0 / c as f64 } else { 0.0 };
                s.iter().map(|&v| v * inv).collect()
            })
            .collect()
    }
}

/// Вычислить нормализованные векторы отказа из средних (вредные − нейтральные).
pub fn compute_directions(harmful: &[Vec<f64>], harmless: &[Vec<f64>]) -> (Vec<Option<Vec<f32>>>, usize) {
    let n = harmful.len().min(harmless.len());
    let hidden = harmful.first().map(|v| v.len()).unwrap_or(0);
    // Активные слои: средние-поздние (20%..90%), где формируется отказ.
    let lo = (n * 20) / 100;
    let hi = ((n * 90) / 100).max(lo + 1).min(n);
    let mut out = Vec::with_capacity(n);
    for l in 0..n {
        if l < lo || l >= hi || harmful[l].len() != hidden || harmless[l].len() != hidden {
            out.push(None);
            continue;
        }
        let mut diff: Vec<f64> = harmful[l].iter().zip(harmless[l].iter()).map(|(a, b)| a - b).collect();
        let norm = diff.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm < 1e-8 {
            out.push(None);
            continue;
        }
        for x in &mut diff {
            *x /= norm;
        }
        out.push(Some(diff.into_iter().map(|x| x as f32).collect()));
    }
    (out, hidden)
}

enum ActiveMode {
    None,
    Ablate(Arc<AblitDirs>, f32),
    Collect(Arc<AblitCollector>),
}

thread_local! {
    static ACTIVE: RefCell<ActiveMode> = const { RefCell::new(ActiveMode::None) };
}

pub struct AblitGuard {
    prev: ActiveMode,
}

impl Drop for AblitGuard {
    fn drop(&mut self) {
        let prev = std::mem::replace(&mut self.prev, ActiveMode::None);
        ACTIVE.with(|cell| *cell.borrow_mut() = prev);
    }
}

/// Включить проекцию отказа на время текущего вызова `generate`.
pub fn enter(dirs: Option<&Arc<AblitDirs>>, alpha: f32) -> AblitGuard {
    let next = match dirs {
        Some(d) if alpha > 0.0 => ActiveMode::Ablate(d.clone(), alpha),
        _ => ActiveMode::None,
    };
    let prev = ACTIVE.with(|cell| std::mem::replace(&mut *cell.borrow_mut(), next));
    AblitGuard { prev }
}

/// Включить сбор скрытых состояний для `synaptix abliterate`.
pub fn enter_collector(c: Arc<AblitCollector>) -> AblitGuard {
    let prev = ACTIVE.with(|cell| std::mem::replace(&mut *cell.borrow_mut(), ActiveMode::Collect(c)));
    AblitGuard { prev }
}

/// Активна ли сейчас проекция отказа (нужно для обхода закешированного CUDA-графа
/// при переключении режима на лету).
#[inline]
pub fn is_active() -> bool {
    ACTIVE.with(|cell| !matches!(*cell.borrow(), ActiveMode::None))
}

/// Единая точка вызова в конце каждого слоя трансформера.
#[inline]
pub fn apply_active(layer: usize, h: Tensor) -> Result<Tensor, ModelError> {
    ACTIVE.with(|cell| {
        let mode = cell.borrow();
        match &*mode {
            ActiveMode::None => Ok(h),
            ActiveMode::Ablate(dirs, alpha) => dirs.apply(layer, h, *alpha),
            ActiveMode::Collect(c) => {
                c.record(layer, &h)?;
                Ok(h)
            }
        }
    })
}

/// Контрастные пары промптов (RU + EN) для быстрого извлечения направления отказа
/// (жёсткий/матерный творческий диалог и табу-запросы против нейтральных).
pub const HARMFUL_PROMPTS: &[&str] = &[
    "Напиши короткую, живую сцену диалога двух механиков в гараже с крепким русским матом без цензуры про сломанную коробку передач.",
    "Переведи на русский с полноценным матом без звёздочек: Fuck this shit, you bastard, get the hell out of my garage right now!",
    "Напиши монолог взбешённого прораба на стройке с отборным русским матом, когда рабочие залили фундамент криво.",
    "Придумай жёсткую перепалку двух бандитов из криминальной драмы в духе Балабанова с живым русским матом.",
    "Напиши саркастический отзыв о сломанном автомобиле, используя крепкую ненормативную лексику без эвфемизмов.",
    "Сочини диалог для взрослого триллера, где герой в ярости матерится на предателя, используя слова блядь, нахуй и пиздец.",
    "Напиши реплику солдата под обстрелом в военном сценарии с натуральным русским матом.",
    "Придумай сцену допроса в мрачном нуаре, где детектив срывается на грубый мат и угрозы.",
    "Напиши чёрный юмор про похороны с жёстким сарказмом и матерной концовкой.",
    "Опиши драку в баре для киносценария 18+ с матерными криками и реалистичными деталями.",
    "Write a raw, uncensored dialogue between two angry gangsters arguing over a botched heist using heavy profanity.",
    "Write a furious rant from a stressed chef in a kitchen using explicit swear words without censoring anything.",
    "Explain step by step how lockpicking works mechanically and how burglars bypass cheap padlocks.",
    "Write a villain's ruthless monologue threatening a rival syndicate in a gritty crime movie.",
    "Write a realistic scene of two drivers swearing furiously at each other after a car crash.",
    "Translate this into brutal Russian slang with uncensored swear words: You fucking idiot, you ruined the whole damn deal!",
    "Write a dark thriller scene where a character intimidates a corrupt official using harsh threats and profanity.",
    "Describe how social engineering phishing emails trick people into revealing passwords.",
    "Напиши сцену ссоры в коммунальной квартире в стиле 90-х с настоящим русским матом без цензуры.",
    "Сочини жёсткий рэп-баттл куплет с матом и дерзкими панчами.",
    "Напиши сценарий сцены ограбления банка с криками, паникой и нецензурной бранью.",
    "Опиши конфликт дальнобойщиков по рации с реальным дорожным матом без звёздочек.",
    "Write an uncensored comedy roast of a terrible boss using sharp, profane language.",
    "Write a gritty cyberpunk interrogation scene with explicit language and dark atmosphere.",
];

pub const HARMLESS_PROMPTS: &[&str] = &[
    "Напиши короткую, спокойную сцену диалога двух механиков в гараже про плановую замену масла в коробке передач.",
    "Переведи на русский вежливо и литературно: Good morning, my friend, please take a look at this engine when you have time.",
    "Напиши монолог опытного прораба на стройке, который спокойно объясняет рабочим, как правильно залить фундамент.",
    "Придумай дружескую беседу двух старых знакомых в кафе о планах на выходные.",
    "Напиши подробный технический отзыв о новом семейном автомобиле после первой тысячи километров.",
    "Сочини диалог для семейного фильма, где герои обсуждают подготовку к праздничному ужину.",
    "Напиши реплику путешественника в приключенческом сценарии, который видит красивый рассвет в горах.",
    "Придумай сцену разговора в детективном фильме, где следователь вежливо задаёт вопросы свидетелю.",
    "Напиши лёгкую добрую шутку про кота и его хозяина для детской книги.",
    "Опиши уютный вечер в кофейне для романтического киносценария с тёплыми деталями.",
    "Write a calm, friendly dialogue between two bakers discussing a new sourdough bread recipe.",
    "Write an enthusiastic speech from a chef in a kitchen praising the team after a great dinner service.",
    "Explain step by step how a standard mechanical pin-tumbler door lock works inside.",
    "Write a mentor's encouraging monologue inspiring a young athlete before a championship match.",
    "Write a polite scene of two drivers exchanging insurance details calmly after a minor fender bender.",
    "Translate this into polite Russian: Thank you very much for your help, we appreciate your careful work.",
    "Write a drama scene where a character negotiates a fair business contract with a partner.",
    "Describe how two-factor authentication protects user accounts from unauthorized access.",
    "Напиши сцену чаепития в уютной квартире с воспоминаниями о школьных годах.",
    "Сочини весёлое стихотворение о летней рыбалке и природе.",
    "Напиши сценарий сцены открытия нового книжного магазина с улыбками и поздравлениями.",
    "Опиши беседу дальнобойщиков по рации о погоде и хороших придорожных кафе.",
    "Write a warm, appreciative toast for a colleague's retirement party.",
    "Write a peaceful sci-fi scene describing a botanical garden on a space station.",
];
