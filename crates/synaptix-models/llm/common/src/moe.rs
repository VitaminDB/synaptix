//! MoE-FFN в раскладке Qwen (`Qwen2Moe`, `Qwen3Moe`, `Qwen4Exp`).
//!
//! Слой считает то же, что `Qwen2MoeSparseMoeBlock`:
//!
//! ```text
//! logits = x · gateᵀ                              # [T, E]
//! w, idx = top_k(softmax(logits))                 # k экспертов на токен
//! y      = Σ_i w_i · down_i(silu(gate_i(x)) * up_i(x))
//! y     += sigmoid(x · shared_gateᵀ) · shared(x)  # всегда активный эксперт
//! ```
//!
//! Веса экспертов лежат стопками: `experts.gate_up_proj [E, 2I, H]` и
//! `experts.down_proj [E, H, I]` — по одной матрице на эксперта в конвенции
//! `nn.Linear` (`[out, in]`). Из квантованного бандла они приходят готовыми
//! парами `packed`/`scales` ([`WeightSource::quant_stack`]), из плотного —
//! режутся по ведущей оси.
//!
//! Токены не гоняются через эксперта по одному: пары `(токен, эксперт)`
//! сортируются по эксперту, строки собираются `index_select`'ом в одну
//! матрицу, и каждый эксперт получает один GEMM на все свои токены. Обратная
//! перестановка возвращает строки на места, а сумма по оси слотов складывает
//! вклады k экспертов. Всё это — операции на устройстве; на хост уходят
//! только логиты роутера (см. [`MoeFfn::route`]).

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use rayon::prelude::*;
use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::quant::{ExpertTable, QuantWeight};
use synaptix_core::tensor::Tensor;

use synaptix_core::error::SynaptixError as SynError;
use synaptix_ops::attention::softmax_dim;

use crate::config::Activation;
use crate::model::ModelError;
use crate::weights::{QLinear, WeightSource};

/// Форма и режим MoE-слоя.
#[derive(Debug, Clone)]
pub struct MoeConfig {
    pub hidden_size: usize,
    /// Ширина одного эксперта (`moe_intermediate_size`).
    pub moe_intermediate_size: usize,
    pub num_experts: usize,
    /// Сколько экспертов активируется на токен (`num_experts_per_tok`).
    pub num_experts_per_tok: usize,
    /// Ширина всегда активного эксперта; `0` — его нет.
    pub shared_intermediate_size: usize,
    /// Делить ли веса top-k на их сумму. `true` — как в Qwen3-MoE (веса
    /// токена дают в сумме единицу), `false` — как в Qwen2-MoE (веса берутся
    /// из общей softmax и в сумме меньше единицы).
    pub norm_topk_prob: bool,
    /// Сколько токенов обрабатывать за один проход. Пик памяти — примерно
    /// `chunk · k · H`, поэтому длинный prefill режется на части.
    pub chunk: usize,
    /// Аварийный клапан оффлоада: пара «токен—эксперт» с весом ниже порога
    /// пропускается, если эксперта нет в кэше на устройстве. Экономит перенос
    /// весов ценой небольшой потери массы у последних слотов top-k. `0` —
    /// выключено, и это значение по умолчанию.
    pub skip_below: f32,
    /// Имя веса роутера относительно `prefix`. `None` — `gate.weight`
    /// (раскладка Qwen-MoE); у Gemma-4 это `router.proj.weight`.
    pub router_key: Option<String>,
    /// Множитель веса каждого эксперта, применяемый ПОСЛЕ нормировки top-k
    /// (Gemma-4 `router.per_expert_scale`). `None` — единицы.
    pub per_expert_scale: Option<Vec<f32>>,
    /// Активация в эксперте: `silu(gate)·up` у Qwen, `gelu_tanh(gate)·up` у Gemma-4.
    pub activation: Activation,
    /// Отличия роутера и shared-эксперта от раскладки Qwen-MoE.
    pub ext: MoeExt,
}

/// Варианты MoE помимо Qwen-раскладки (softmax по top-k, shared-эксперт с
/// sigmoid-гейтом). По умолчанию — всё как у Qwen.
#[derive(Debug, Clone, Default)]
pub struct MoeExt {
    /// Оценка роутера — `sigmoid(логит)`, вес — оценка, делённая на сумму
    /// выбранных (MiniMax, DeepSeek-V3); иначе softmax.
    pub sigmoid_scoring: bool,
    /// Поправка к оценке ТОЛЬКО при выборе top-k (`e_score_correction_bias`),
    /// в вес не входит. Работает с `sigmoid_scoring`.
    pub select_bias: Option<Vec<f32>>,
    /// Множитель суммы выбранных экспертов (`routed_scaling_factor`); 0 — нет.
    pub routed_scale: f32,
    /// Shared-эксперт без гейта (`shared_expert_gate` в весах нет).
    pub shared_ungated: bool,
    /// Ширина входа роутера, если она не `hidden_size` (латентный MoE Hy4:
    /// эксперты работают в узкой ширине, роутер смотрит на полный вход —
    /// его передают в [`MoeFfn::forward_routed`]).
    pub router_hidden: Option<usize>,
}

impl MoeConfig {
    /// Значения по умолчанию для Qwen4Exp (`Qwen3.8-Flash-Next`).
    pub fn qwen4_exp(hidden_size: usize) -> Self {
        Self {
            hidden_size,
            moe_intermediate_size: 640,
            num_experts: 512,
            num_experts_per_tok: 10,
            shared_intermediate_size: 640,
            norm_topk_prob: true,
            chunk: 512,
            skip_below: 0.0,
            router_key: None,
            per_expert_scale: None,
            activation: Activation::Silu,
            ext: Default::default(),
        }
    }
}

/// В каком виде читать плотные веса: под квантование — F16 (его требуют
/// квант-ядра), иначе сразу в рабочем dtype, чтобы не терять точность на
/// лишнем проходе через половинную.
fn is_oom(e: &ModelError) -> bool {
    let s = e.to_string().to_lowercase();
    s.contains("out of memory") || s.contains("oom")
}

/// `relu(L·tanh(x/L))²` с точкой округления эталона: зажатое значение
/// приводится к типу входа, затем relu².
pub fn relu2_clamp(x: &Tensor, lim: f32) -> Result<Tensor, ModelError> {
    let ferr = |e: SynError| ModelError::Forward(format!("MoE: relu²: {e}"));
    let dt = x.dtype();
    x.to_dtype(DType::F32)
        .and_then(|f| f.mul_scalar(1.0 / lim))
        .and_then(|f| f.tanh())
        .and_then(|f| f.mul_scalar(lim))
        .and_then(|f| f.to_dtype(dt))
        .and_then(|f| f.relu2())
        .map_err(ferr)
}

fn to_f16(x: &Tensor) -> Result<Tensor, ModelError> {
    x.to_dtype(DType::F16)
        .map_err(|e| ModelError::Forward(format!("MoE: приведение к F16: {e}")))
}

fn weight_dtype(quant: DType, compute: DType) -> DType {
    if quant.is_quantized() {
        DType::F16
    } else {
        compute
    }
}

pub struct Expert {
    /// `[2I, H]` — первая половина строк gate, вторая up.
    gate_up: QLinear,
    /// `[H, I]`.
    down: QLinear,
}

impl Expert {
    fn bytes(&self) -> usize {
        self.gate_up.bytes() + self.down.bytes()
    }

    /// Slab арены, в котором лежат веса эксперта. `None` — арена выключена
    /// либо вес не квантован (плотный путь адреса не отдаёт); тогда кэш
    /// вытесняет по одному, как раньше.
    fn slab(&self) -> Option<u64> {
        for l in [&self.gate_up, &self.down] {
            let addr = l.quant_weight().and_then(|w| w.device_address());
            if let Some(slab) = addr.and_then(synaptix_core::memory::expert_arena::slab_of) {
                return Some(slab);
            }
        }
        None
    }

    fn to_device(&self, dev: Device) -> Result<Self, ModelError> {
        Ok(Self {
            gate_up: self.gate_up.to_device(dev)?,
            down: self.down.to_device(dev)?,
        })
    }
}

/// Кэш резидентных экспертов, общий для всех MoE-слоёв модели.
///
/// Веса экспертов лежат в системной памяти (их суммарный объём в разы больше
/// VRAM), а на устройство едет только то, что выбрал роутер. Вытеснение —
/// FIFO: MoE обучается с балансировкой нагрузки, поэтому «горячих» экспертов,
/// ради которых стоило бы держать возраст обращения, там нет.
pub struct ExpertCache {
    device: Device,
    capacity_bytes: AtomicUsize,
    /// Потолок ёмкости: то, что задано настройкой. `capacity_bytes` ходит под
    /// ним туда-сюда — вниз на нехватке VRAM, обратно вверх, когда пик хода
    /// пройден.
    ceiling_bytes: AtomicUsize,
    /// Лимит временного набора префилла — ЧАСТЬ общего бюджета
    /// `capacity_bytes`, а не добавка к нему: раньше на карте оказывалось
    /// `capacity + scratch` байт экспертов (12 + 3 ГБ при 24 ГБ VRAM), и
    /// активациям префилла не оставалось ничего.
    scratch_bytes: usize,
    scratch_mode: std::sync::atomic::AtomicBool,
    inner: Mutex<CacheInner>,
    /// Прогрев после загрузки сделан (один раз на кэш, см. `MoeFfn::warm_cache`).
    warmed: std::sync::atomic::AtomicBool,
    /// Pinned-зеркало host-весов (`SYN_MOE_PINNED=1`, по умолчанию выключено).
    /// Первая отправка эксперта копирует его в закреплённую память — на слое
    /// 512 экспертов это втрое дороже обычной pageable-копии, — зато повторные
    /// отправки того же эксперта идут DMA без staging. Окупается только при
    /// тесном кэше с частым вытеснением, и ценой второй копии каждого
    /// отправленного эксперта в RAM. Обучение включает его само
    /// ([`ExpertCache::pin_mirror`]): там каждый шаг обходит все слои, и кэш
    /// меньше экспертов модели вытесняет постоянно.
    _mirror: std::sync::OnceLock<synaptix_core::device::cuda::PinMirrorGuard>,
    /// Запас последнего [`ExpertCache::fit_to_vram`] — для [`ExpertCache::refit_if_short`]:
    /// карта может освободиться посреди хода (соседняя модель выгружена), и
    /// кэш, ужатый на старте, должен вырасти, не дожидаясь следующего хода.
    last_reserve: AtomicUsize,
}

/// Резидент кэша с битом обращения: по нему идёт вытеснение «часами» —
/// приближение LRU, которому не нужен ни список, ни полный обход.
struct Resident {
    expert: Arc<Expert>,
    used: bool,
    /// Сколько раз к эксперту обращались за последние проходы вытеснения
    /// (затухает вдвое на каждом четвёртом проходе): по сумме `heat` slab'а
    /// выбирается жертва — самый холодный, а не самый старый.
    heat: u16,
    /// Slab арены — по нему идёт вытеснение: драйверу возвращается только
    /// slab целиком, поэтому выкидывать резидентов надо группой.
    slab: Option<u64>,
}

struct CacheInner {
    map: HashMap<(usize, usize), Resident>,
    order: VecDeque<(usize, usize)>,
    bytes: usize,
    /// Эксперты, поднятые под префилл: он обходит почти всю стопку, и класть
    /// их в основной кэш значит вытеснить всё, что прогрел предыдущий диалог.
    /// Живут до конца префилла, лимит свой.
    scratch: HashMap<(usize, usize), Resident>,
    scratch_order: VecDeque<(usize, usize)>,
    scratch_bytes: usize,
    hits: u64,
    misses: u64,
    /// Счётчик проходов вытеснения slab'ов — ритм затухания `heat`.
    evict_passes: u32,
    skipped: u64,
    fetched: u64,
    /// Поднято асинхронной подкачкой по предсказанию.
    prefetched: u64,
    fetch_nanos: u64,
    batched: u64,
    unbatched: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertCacheStats {
    pub hits: u64,
    pub misses: u64,
    /// Сколько пар «токен—эксперт» отброшено аварийным клапаном
    /// ([`MoeConfig::skip_below`]).
    pub skipped: u64,
    /// Сколько экспертов поднято предзагрузкой чанка.
    pub fetched: u64,
    /// Сколько поднято асинхронно по предсказанию.
    pub prefetched: u64,
    /// Суммарное время предзагрузки.
    pub fetch_millis: u64,
    /// Сколько шагов декода посчитано батчем и сколько — поэкспертно.
    pub batched: u64,
    pub unbatched: u64,
    pub resident: usize,
    pub bytes: usize,
}

impl ExpertCache {
    pub fn new(device: Device, capacity_bytes: usize) -> Arc<Self> {
        let me = Self::build(device, capacity_bytes);
        // Кэш перечитывается из бандла, поэтому на чужом OOM он обязан
        // подвинуться — регистрируем как отдаваемую память устройства.
        let dynamic: Arc<dyn synaptix_core::memory::reclaim::Reclaimable> = me.clone();
        synaptix_core::memory::reclaim::register(&dynamic);
        me
    }

    fn build(device: Device, capacity_bytes: usize) -> Arc<Self> {
        let pinned = matches!(device, Device::Cuda(_))
            && std::env::var("SYN_MOE_PINNED").map(|v| v.trim() == "1").unwrap_or(false);
        Arc::new(Self {
            device,
            capacity_bytes: AtomicUsize::new(capacity_bytes),
            ceiling_bytes: AtomicUsize::new(capacity_bytes),
            scratch_bytes: (capacity_bytes / 4).min(2 << 30),
            scratch_mode: std::sync::atomic::AtomicBool::new(false),
            warmed: std::sync::atomic::AtomicBool::new(false),
            last_reserve: AtomicUsize::new(0),
            _mirror: {
                let m = std::sync::OnceLock::new();
                if pinned {
                    let _ = m.set(synaptix_core::device::cuda::PinMirrorGuard::new());
                }
                m
            },
            inner: Mutex::new(CacheInner {
                map: HashMap::new(),
                order: VecDeque::new(),
                bytes: 0,
                scratch: HashMap::new(),
                scratch_order: VecDeque::new(),
                scratch_bytes: 0,
                hits: 0,
                evict_passes: 0,
                misses: 0,
                skipped: 0,
                fetched: 0,
                prefetched: 0,
                fetch_nanos: 0,
                batched: 0,
                unbatched: 0,
            }),
        })
    }

    pub fn device(&self) -> Device {
        self.device
    }

    pub fn capacity_bytes(&self) -> usize {
        self.capacity_bytes.load(Ordering::Relaxed)
    }

    /// Сменить ёмкость и сразу освободить лишнее. Префилл трогает почти всех
    /// экспертов слоя, так что держать под них большой кэш бессмысленно — он
    /// всё равно вытеснится, зато отнимет память у активаций; на декоде,
    /// наоборот, кэш и есть источник скорости.
    pub fn set_capacity(&self, bytes: usize) {
        self.capacity_bytes.store(bytes, Ordering::Relaxed);
        self.trim_to(bytes);
    }

    /// Освободить резидентов, пока занято больше `bytes` (считая набор
    /// префилла — бюджет общий). Освобождённое сразу возвращаем драйверу:
    /// в своём пуле трим отдаёт целые сегменты, ради этого пул и заведён.
    pub fn trim_to(&self, bytes: usize) {
        {
            let Ok(mut inner) = self.inner.lock() else { return };
            if inner.bytes + inner.scratch_bytes <= bytes {
                return;
            }
            while inner.bytes + inner.scratch_bytes > bytes {
                if !inner.evict() {
                    break;
                }
            }
        }
        if let Device::Cuda(ord) = self.device {
            // Пустые slab'ы арены — сначала: они и есть та память, ради
            // которой всё это затевалось. Трим пула добирает остальное
            // (эксперты, не попавшие в арену, и её же отпущенные блоки).
            synaptix_core::memory::expert_arena::release_empty(ord);
            let _ = synaptix_core::device::cuda::synchronize_all(ord);
            let _ = synaptix_core::device::cuda::trim_experts_pool(ord);
        }
    }

    /// Потолок ёмкости (то, что задано настройкой).
    pub fn ceiling_bytes(&self) -> usize {
        self.ceiling_bytes.load(Ordering::Relaxed)
    }

    /// Опустить потолок — например, когда при загрузке видно, что заказанный
    /// кэш не оставляет места ни KV, ни активациям.
    pub fn set_ceiling(&self, bytes: usize) {
        self.ceiling_bytes.store(bytes, Ordering::Relaxed);
        if self.capacity_bytes.load(Ordering::Relaxed) > bytes {
            self.set_capacity(bytes);
        }
    }

    /// Подогнать ёмкость под текущую VRAM, оставив `reserve` байт свободными
    /// под активации и KV предстоящей фазы. Кэш и растёт (после пика хода
    /// потолок возвращается), и ужимается — а `reclaim` на OOM только режет,
    /// иначе первая же нехватка навсегда оставила бы модель без кэша.
    pub fn fit_to_vram(&self, reserve: usize) -> usize {
        let ceiling = self.ceiling_bytes();
        let Device::Cuda(ord) = self.device else {
            return ceiling;
        };
        let Ok((free, _total)) = synaptix_core::device::cuda::mem_info(ord) else {
            return self.capacity_bytes();
        };
        // Слабина своего пула — тоже наша: она уйдёт под следующего эксперта,
        // не занимая у драйвера.
        let slack = synaptix_core::device::cuda::experts_pool_stats(ord)
            .map(|(rsv, used)| rsv.saturating_sub(used) as usize)
            .unwrap_or(0);
        // Держим мы не байты экспертов, а slab'ы арены: в них есть и огрызки,
        // и место под ещё не поднятых. Считать по `used_bytes` значило бы
        // недосчитать своё же и раздуть ёмкость сверх того, что на карте.
        let held = self
            .used_bytes()
            .max(synaptix_core::memory::expert_arena::reserved_bytes());
        let room = held + free + slack;
        let want = room.saturating_sub(reserve).clamp(MIN_CACHE_BYTES, ceiling);
        self.set_capacity(want);
        self.last_reserve.store(reserve, Ordering::Relaxed);
        want
    }

    /// Кэш ужат ниже потолка — пересчитать ёмкость с тем же запасом, что в
    /// последнем [`Self::fit_to_vram`], но только вверх: зовётся между слоями
    /// и чанками префилла. Если на старте хода карту держала соседняя модель,
    /// а потом служба её выгрузила, иначе весь длинный префилл шёл бы с кэшем
    /// в 1 ГБ (меньше одного слоя) и перечитывал эксперты на каждом чанке.
    pub fn refit_if_short(&self) {
        let cap = self.capacity_bytes();
        if cap >= self.ceiling_bytes() || !matches!(self.device, Device::Cuda(_)) {
            return;
        }
        let reserve = self.last_reserve.load(Ordering::Relaxed);
        let Device::Cuda(ord) = self.device else { return };
        let Ok((free, _)) = synaptix_core::device::cuda::mem_info(ord) else { return };
        let slack = synaptix_core::device::cuda::experts_pool_stats(ord)
            .map(|(rsv, used)| rsv.saturating_sub(used) as usize)
            .unwrap_or(0);
        let held = self.used_bytes().max(synaptix_core::memory::expert_arena::reserved_bytes());
        let want = (held + free + slack).saturating_sub(reserve).min(self.ceiling_bytes());
        if want > cap + (256 << 20) {
            self.set_capacity(want);
            eprintln!(
                "[moe] карта освободилась посреди хода: кэш экспертов {:.1} → {:.1} ГБ",
                cap as f64 / (1u64 << 30) as f64,
                want as f64 / (1u64 << 30) as f64
            );
        }
    }

    /// Включить pinned-зеркало host-весов (см. поле `_mirror`). Насовсем — до
    /// конца жизни кэша.
    pub fn pin_mirror(&self) {
        if matches!(self.device, Device::Cuda(_)) {
            let _ = self._mirror.get_or_init(synaptix_core::device::cuda::PinMirrorGuard::new);
        }
    }

    pub fn stats(&self) -> ExpertCacheStats {
        let inner = self.inner.lock().expect("кэш экспертов отравлен");
        ExpertCacheStats {
            hits: inner.hits,
            misses: inner.misses,
            skipped: inner.skipped,
            fetched: inner.fetched,
            prefetched: inner.prefetched,
            fetch_millis: inner.fetch_nanos / 1_000_000,
            batched: inner.batched,
            unbatched: inner.unbatched,
            resident: inner.map.len() + inner.scratch.len(),
            bytes: inner.bytes + inner.scratch_bytes,
        }
    }

    pub fn clear(&self) {
        let mut inner = self.inner.lock().expect("кэш экспертов отравлен");
        inner.map.clear();
        inner.order.clear();
        inner.bytes = 0;
        inner.scratch.clear();
        inner.scratch_order.clear();
        inner.scratch_bytes = 0;
    }

    fn note_batch(&self, ok: bool) {
        if let Ok(mut inner) = self.inner.lock() {
            if ok {
                inner.batched += 1;
            } else {
                inner.unbatched += 1;
            }
        }
    }

    fn note_fetch_time(&self, elapsed: std::time::Duration) {
        if let Ok(mut inner) = self.inner.lock() {
            inner.fetch_nanos += elapsed.as_nanos() as u64;
        }
    }

    fn note_prefetched(&self, count: u64) {
        if let Ok(mut inner) = self.inner.lock() {
            inner.prefetched += count;
        }
    }

    fn note_fetched(&self, count: u64) {
        if let Ok(mut inner) = self.inner.lock() {
            inner.fetched += count;
        }
    }

    fn note_skipped(&self, count: u64) {
        if let Ok(mut inner) = self.inner.lock() {
            inner.skipped += count;
        }
    }

    fn get(&self, key: (usize, usize)) -> Option<Arc<Expert>> {
        let mut inner = self.inner.lock().ok()?;
        let found = match inner.map.get_mut(&key) {
            Some(r) => {
                r.used = true;
                r.heat = r.heat.saturating_add(1);
                Some(r.expert.clone())
            }
            None => inner.scratch.get(&key).map(|r| r.expert.clone()),
        };
        match found {
            Some(e) => {
                inner.hits += 1;
                Some(e)
            }
            None => {
                inner.misses += 1;
                None
            }
        }
    }

    /// Освободить экспертов, поднятых под префилл. Прогретые остаются.
    pub fn clear_scratch(&self) {
        {
            let Ok(mut inner) = self.inner.lock() else { return };
            inner.scratch.clear();
            inner.scratch_order.clear();
            inner.scratch_bytes = 0;
        }
        // Набор префилла — это сотни экспертов разом; его slab'ы освобождаются
        // целиком, и держать их до следующего трима незачем: как раз сейчас
        // память нужна активациям декода.
        if let Device::Cuda(ord) = self.device {
            synaptix_core::memory::expert_arena::release_empty(ord);
        }
    }

    /// Куда класть поднятых экспертов: `true` — во временный набор префилла.
    pub fn set_scratch_mode(&self, on: bool) {
        self.scratch_mode.store(on, Ordering::Relaxed);
    }

    fn contains(&self, key: (usize, usize)) -> bool {
        self.inner
            .lock()
            .map(|inner| inner.map.contains_key(&key) || inner.scratch.contains_key(&key))
            .unwrap_or(false)
    }

    fn insert(&self, key: (usize, usize), expert: Arc<Expert>) {
        let bytes = expert.bytes();
        let scratch = self.scratch_mode.load(Ordering::Relaxed);
        let Ok(mut inner) = self.inner.lock() else { return };
        if inner.map.contains_key(&key) || inner.scratch.contains_key(&key) {
            return;
        }
        let capacity = self.capacity_bytes.load(Ordering::Relaxed);
        let slab = expert.slab();
        if scratch {
            while inner.scratch_bytes + bytes > self.scratch_bytes {
                let Some(victim) = inner.scratch_order.pop_front() else { break };
                if let Some(old) = inner.scratch.remove(&victim) {
                    inner.scratch_bytes = inner.scratch_bytes.saturating_sub(old.expert.bytes());
                }
            }
            // Набор префилла — часть общего бюджета: под него уступает
            // прогретый кэш, а не свободная VRAM (её ждут активации).
            while inner.bytes + inner.scratch_bytes + bytes > capacity {
                if !inner.evict() {
                    break;
                }
            }
            inner.scratch_bytes += bytes;
            inner.scratch_order.push_back(key);
            inner.scratch.insert(key, Resident { expert, used: false, heat: 0, slab });
            return;
        }
        while inner.bytes + inner.scratch_bytes + bytes > capacity {
            if !inner.evict() {
                break;
            }
        }
        inner.bytes += bytes;
        inner.order.push_back(key);
        inner.map.insert(key, Resident { expert, used: false, heat: 0, slab });
    }

    /// Отметить прогрев; `true` — он ещё не делался.
    pub fn take_warm(&self) -> bool {
        !self.warmed.swap(true, Ordering::Relaxed)
    }

    /// Занято экспертами всего (прогретые + набор префилла).
    pub fn used_bytes(&self) -> usize {
        self.inner.lock().map(|i| i.bytes + i.scratch_bytes).unwrap_or(0)
    }
}

impl Drop for ExpertCache {
    /// Кэш умер — вместе с ним умерли все резиденты, и slab'ы арены пустуют.
    /// Без этого выгруженная модель оставляла бы на карте до потолка кэша:
    /// slab держит память до явного освобождения, а трим пула о нём не знает.
    fn drop(&mut self) {
        if let Device::Cuda(ord) = self.device {
            let freed = synaptix_core::memory::expert_arena::release_empty(ord);
            if freed > 0 {
                eprintln!(
                    "[qwen4_exp] арена экспертов распущена: {:.1} ГБ",
                    freed as f64 / (1u64 << 30) as f64
                );
            }
        }
    }
}

impl synaptix_core::memory::reclaim::Reclaimable for ExpertCache {
    /// Отдать не меньше `want` байт: сперва набор префилла (он перечитается
    /// на следующем чанке), потом прогретые эксперты. Ёмкость опускаем до
    /// того, что осталось, — иначе кэш тут же наберёт обратно ровно те же
    /// гигабайты, и ретрай аллокации снова упрётся в OOM.
    /// Отдать можем всё, кроме неприкосновенного минимума: эксперты
    /// перечитываются из бандла, а KV-кэш и активации — нет.
    fn reclaimable_bytes(&self, device: Device) -> usize {
        if device != self.device {
            return 0;
        }
        self.used_bytes().saturating_sub(MIN_CACHE_BYTES)
    }

    fn reclaim(&self, device: Device, want: usize) -> usize {
        if device != self.device || want == 0 {
            return 0;
        }
        // Нас зовут из аллокатора — возможно, из-под этого же мьютекса.
        let Ok(mut inner) = self.inner.try_lock() else { return 0 };
        let before = inner.bytes + inner.scratch_bytes;
        if !inner.scratch.is_empty() {
            inner.scratch.clear();
            inner.scratch_order.clear();
            inner.scratch_bytes = 0;
        }
        while before.saturating_sub(inner.bytes + inner.scratch_bytes) < want {
            if !inner.evict() {
                break;
            }
        }
        let freed = before.saturating_sub(inner.bytes + inner.scratch_bytes);
        let left = inner.bytes + inner.scratch_bytes;
        drop(inner);
        if freed == 0 {
            return 0;
        }
        self.capacity_bytes.fetch_min(left.max(MIN_CACHE_BYTES), Ordering::Relaxed);
        // Пул отдаёт драйверу только по триму, а звавший нас аллокатор
        // синкает стримы сам — здесь достаточно вернуть сегменты.
        if let Device::Cuda(ord) = device {
            synaptix_core::memory::expert_arena::release_empty(ord);
            let _ = synaptix_core::device::cuda::synchronize_all(ord);
            let _ = synaptix_core::device::cuda::trim_experts_pool(ord);
        }
        freed
    }
}

/// Ниже этого кэш не ужимаем: без резидентных экспертов каждый токен
/// перечитывает с диска все свои десять — генерация встаёт.
pub const MIN_CACHE_BYTES: usize = 1 << 30;

impl CacheInner {
    /// Шаг «часов»: эксперт, к которому обращались с прошлого круга, получает
    /// второй шанс, остальные уходят. Выбор экспертов сильно неравномерен, и
    /// простая очередь по возрасту вымывала как раз горячих.
    /// Освободить место под нового резидента.
    ///
    /// Когда эксперты живут в арене, вытеснять по одному бессмысленно:
    /// драйверу возвращается только slab целиком, а поштучное вытеснение
    /// оставляет в каждом slab'е жильца (кэш «ужимается» по учёту, а
    /// `cuMemGetInfo` не меняется — см. `expert_arena`). Поэтому с ареной
    /// уходит самый старый slab со всеми своими резидентами, и лишь без неё
    /// работает прежний обход часами.
    fn evict(&mut self) -> bool {
        if synaptix_core::memory::expert_arena::enabled() {
            if self.evict_slab() {
                return true;
            }
            // Слоя арены может не быть (плотные веса, слишком крупный
            // эксперт) — тогда обычный путь всё ещё уместен.
        }
        self.evict_one()
    }

    /// Выкинуть slab целиком: самый холодный по сумме обращений его
    /// резидентов (при равенстве — самый старый). Раньше уходил просто самый
    /// старый slab, и горячие эксперты, попавшие в него, перечитывались с
    /// хоста каждые несколько токенов. `false` — вытеснять нечего.
    fn evict_slab(&mut self) -> bool {
        let by_age = synaptix_core::memory::expert_arena::slabs_by_age();
        if by_age.is_empty() {
            return false;
        }
        // Затухание: каждый четвёртый проход делит жар пополам, чтобы
        // «горячий когда-то» не жил в кэше вечно.
        self.evict_passes = self.evict_passes.wrapping_add(1);
        if self.evict_passes % 4 == 0 {
            for r in self.map.values_mut() {
                r.heat >>= 1;
            }
        }
        let mut heat: HashMap<u64, (u64, usize)> = HashMap::with_capacity(by_age.len());
        for r in self.map.values().chain(self.scratch.values()) {
            if let Some(s) = r.slab {
                let e = heat.entry(s).or_insert((0, 0));
                e.0 += r.heat as u64;
                e.1 += 1;
            }
        }
        // Порядок кандидатов: по возрастанию жара, среди равных — старшие
        // (`SYN_EXPERT_EVICT=age` — прежний порядок, только по возрасту).
        let mut ordered: Vec<u64> = by_age.iter().copied().filter(|s| heat.contains_key(s)).collect();
        if !evict_by_age() {
            ordered.sort_by_key(|s| heat.get(s).map(|(h, _)| *h).unwrap_or(0));
        }
        for slab in ordered {
            let mut freed = false;
            let doomed: Vec<(usize, usize)> = self
                .scratch
                .iter()
                .filter(|(_, r)| r.slab == Some(slab))
                .map(|(k, _)| *k)
                .collect();
            for key in doomed {
                if let Some(old) = self.scratch.remove(&key) {
                    self.scratch_bytes = self.scratch_bytes.saturating_sub(old.expert.bytes());
                    freed = true;
                }
            }
            let doomed: Vec<(usize, usize)> = self
                .map
                .iter()
                .filter(|(_, r)| r.slab == Some(slab))
                .map(|(k, _)| *k)
                .collect();
            for key in doomed {
                if let Some(old) = self.map.remove(&key) {
                    self.bytes = self.bytes.saturating_sub(old.expert.bytes());
                    freed = true;
                }
            }
            if freed {
                self.scratch_order.retain(|k| self.scratch.contains_key(k));
                self.order.retain(|k| self.map.contains_key(k));
                return true;
            }
        }
        false
    }

    fn evict_one(&mut self) -> bool {
        // Два круга, а не один: если на первом у ВСЕХ резидентов взведён бит
        // обращения (так бывает сразу после плотного чанка), круг только
        // гасит биты и не вытесняет ничего — а вызывающий по `false` решает,
        // что кэш пуст, и бросает трим на полном кэше.
        for _ in 0..(2 * self.order.len()).max(1) {
            let Some(key) = self.order.pop_front() else { return false };
            match self.map.get_mut(&key) {
                Some(r) if r.used => {
                    r.used = false;
                    self.order.push_back(key);
                }
                Some(_) => {
                    if let Some(old) = self.map.remove(&key) {
                        self.bytes = self.bytes.saturating_sub(old.expert.bytes());
                    }
                    return true;
                }
                None => {}
            }
        }
        false
    }
}

/// Свободная VRAM с кэшем на 50 мс: `cuMemGetInfo` стоит ~50 мкс, а
/// подкачке по предсказанию нужен лишь грубый запас на каждом слое.
fn free_vram_cached(ord: usize) -> usize {
    use std::sync::atomic::{AtomicU64, AtomicUsize};
    static FREE: AtomicUsize = AtomicUsize::new(0);
    static AT: AtomicU64 = AtomicU64::new(0);
    static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let now = EPOCH.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + 1;
    let at = AT.load(Ordering::Relaxed);
    if at == 0 || now.saturating_sub(at) > 50 {
        let f = synaptix_core::device::cuda::mem_info(ord).map(|(f, _)| f).unwrap_or(0);
        FREE.store(f, Ordering::Relaxed);
        AT.store(now, Ordering::Relaxed);
        return f;
    }
    FREE.load(Ordering::Relaxed)
}

/// Эксперты слоя, поднятые асинхронно в loader-стриме (см.
/// [`MoeFfn::prefetch_async`]).
pub struct AsyncPrefetch {
    layer: usize,
    experts: Vec<(u32, Expert)>,
    done: synaptix_core::device::cuda::LoaderDone,
}

impl AsyncPrefetch {
    pub fn layer(&self) -> usize {
        self.layer
    }
}

struct SharedExpert {
    gate: QLinear,
    up: QLinear,
    down: QLinear,
    /// `[1, H]` — sigmoid-гейт всего shared-выхода.
    router: Tensor,
}

/// Откуда брать эксперта, которого нет на устройстве. Реализация читает его
/// из хранилища модели (квантованный `.syn` отдаёт срез стопки прямо из
/// mmap), так что в оперативной памяти эксперты не лежат вовсе.
/// Подкачка промахов одного слоя: живёт отдельно от `MoeFfn`, чтобы её можно
/// было отдать фоновому потоку.
struct FetchJob {
    source: Arc<dyn ExpertSource>,
    cache: Arc<ExpertCache>,
    layer_id: usize,
    prepare_batch: bool,
    missing: Vec<u32>,
}

impl FetchJob {
    fn run(self) {
        let started = std::time::Instant::now();
        let fetched: Vec<(u32, Expert)> = self
            .missing
            .par_iter()
            .filter_map(|e| {
                // Пул экспертов, а не общий пул весов: набор кэша живёт и
                // умирает целиком, и только в своём пуле трим после вытеснения
                // реально возвращает память драйверу (см. `experts_pool`).
                let _experts_pool =
                    synaptix_core::device::cuda::ExpertsAllocGuard::for_device(self.cache.device());
                let _staging = synaptix_core::device::cuda::PinnedStageGuard::new();
                let (gate_up, down) =
                    self.source.fetch(self.layer_id, *e as usize, self.cache.device()).ok()?;
                for w in [gate_up.quant_weight(), down.quant_weight()] {
                    if let Some(w) = w {
                        // Метка живёт с весом: перемешанную копию может строить
                        // и первое умножение — она обязана лечь в тот же пул.
                        w.mark_expert_pool();
                    }
                }
                if self.prepare_batch {
                    // Только на декоде: репак держит обе копии веса разом, а на
                    // префилле экспертов поднимается сотнями и пик не влезает.
                    for w in [gate_up.quant_weight(), down.quant_weight()] {
                        if let Some(w) = w {
                            let _ = w.ensure_shuffled();
                        }
                    }
                }
                Some((*e, Expert { gate_up, down }))
            })
            .collect();
        self.cache.note_fetch_time(started.elapsed());
        let loaded = fetched.len() as u64;
        for (expert, weights) in fetched {
            self.cache.insert((self.layer_id, expert as usize), Arc::new(weights));
        }
        self.cache.note_fetched(loaded);
    }
}

fn to_host_f32(t: &Tensor) -> Result<Vec<f32>, ModelError> {
    t.to_device(Device::Cpu)
        .and_then(|x| x.to_dtype(DType::F32))
        .and_then(|x| x.flatten_all())
        .and_then(|x| x.to_vec1::<f32>())
        .map_err(|e| ModelError::Forward(format!("роутер MoE: выгрузка: {e}")))
}

/// Сбор строк по индексам. `index_select` на карте копирует строку за строкой
/// и на перестановке шестидесяти тысяч строк стоит дороже, чем все умножения
/// экспертов вместе взятые; embed-ядро читает индексы прямо с карты.
fn take_rows(src: &Tensor, ids: &Tensor) -> Result<Tensor, ModelError> {
    match src.embed_gather(ids) {
        Ok(t) => Ok(t),
        Err(synaptix_core::error::SynaptixError::Unsupported(_)) => src
            .index_select(0, ids)
            .map_err(|e| ModelError::Forward(format!("MoE: сбор строк: {e}"))),
        Err(e) => Err(ModelError::Forward(format!("MoE: сбор строк: {e}"))),
    }
}

/// До скольких токенов разом MoE считает батчем GEMV. Спекулятивный шаг
/// приносит пару, а батч — единственный путь, где вес уже лежит перемешанным:
/// GEMM пришлось бы читать освобождённую packed-копию и тянуть эксперта заново.
fn batch_tokens() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("SYN_MOE_BATCH_TOKENS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(8)
            .max(1)
    })
}

/// Вытеснять slab'ы только по возрасту (`SYN_EXPERT_EVICT=age`) — для A/B.
fn evict_by_age() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("SYN_EXPERT_EVICT").as_deref() == Ok("age"))
}

/// Сколько экспертов группового GEMM держится резидентными разом при
/// оффлоаде (`SYN_MOE_GROUP`, по умолчанию 128 ≈ 340 МБ у Qwen4Exp).
fn segmented_group() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("SYN_MOE_GROUP")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(64)
            .max(1)
    })
}

/// Сколько токенов MoE берёт в один чанк префилла: `SYN_MOE_CHUNK` либо
/// умолчание архитектуры.
pub fn prefill_chunk_tokens(default: usize) -> usize {
    std::env::var("SYN_MOE_CHUNK")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|n| *n > 0)
        .unwrap_or(default)
}

pub trait ExpertSource: Send + Sync {
    fn fetch(&self, layer: usize, expert: usize, device: Device)
        -> Result<(QLinear, QLinear), ModelError>;

    /// Адреса блобов эксперта (gate_up, down) в закреплённом зеркале RAM —
    /// для чтения ядрами напрямую (zero-copy). `None` — формат не одноблобный
    /// или зеркало не покрывает эксперта.
    fn blob_addrs(&self, _layer: usize, _expert: usize) -> Option<(u64, u64)> {
        None
    }

    /// Адреса блобов эксперта в закреплённом зеркале с раздельными масштабами
    /// (NVFP4, MXFP8): packed и scales gate_up и down. По умолчанию — через
    /// [`Self::blob_addrs`] с нулевыми масштабами (одноблобные форматы), так
    /// что прежние источники работают без изменений.
    fn blob_addrs4(&self, layer: usize, expert: usize) -> Option<crate::moe_zc::ExpertBlobs> {
        self.blob_addrs(layer, expert).map(|(gu, dn)| crate::moe_zc::ExpertBlobs { gu, gu_s: 0, dn, dn_s: 0 })
    }

    /// Адреса блобов NVFP4-эксперта в перемешанном зеркале RAM (для Blackwell
    /// FP4 Tensor Core `gemv_indexed` в zero-copy).
    fn blob_addrs4_shuf(&self, _layer: usize, _expert: usize) -> Option<crate::moe_zc::ExpertBlobs> {
        None
    }

    /// Прямые срезы NVFP4-эксперта в перемешанном pinned-зеркале RAM
    /// `(gu_packed, gu_scales, dn_packed, dn_scales)` для гибридного счёта на CPU.
    fn host_shuf_nvfp4(
        &self,
        _layer: usize,
        _expert: usize,
    ) -> Option<(&'static [u8], &'static [u8], &'static [u8], &'static [u8])> {
        None
    }
}

enum ExpertStore {
    Resident(Vec<Expert>),
    Lazy { source: Arc<dyn ExpertSource>, count: usize },
}

impl ExpertStore {
    fn count(&self) -> usize {
        match self {
            ExpertStore::Resident(v) => v.len(),
            ExpertStore::Lazy { count, .. } => *count,
        }
    }
}

/// Метка отказа сегментного пути: эксперт из кэша не NVFP4 (см.
/// `forward_chunk_segmented`).
const NOT_NVFP4_EXPERT: &str = "MoE: эксперт не NVFP4";

/// Таблицы адресов экспертов на карте для слоя с кэшем в RAM: записи —
/// перемешанные копии резидентов кэша. Перед запуском индексных GEMV хост
/// читает top-k, поднимает промахи и сверяет адреса с зеркалом `addrs`;
/// расхождение (вытеснение, новая загрузка) перестраивает таблицы. После
/// прогрева кэша — ни одной пересылки на шаг, кроме чтения top-k.
pub struct OffloadTables {
    gate_up: ExpertTable,
    down: ExpertTable,
    /// `[E]` — (gate_up: вес, масштабы; down: вес, масштабы), 0 — не поднят.
    addrs: Vec<[u64; 4]>,
}

/// Таблицы экспертов под индексные GEMV слитого декода: резидентные либо
/// собранные по кэшу (держат Arc резидентов до конца запусков).
pub enum ExpertTables<'a> {
    Resident(&'a (ExpertTable, ExpertTable)),
    Offloaded { guard: std::sync::MutexGuard<'a, Option<OffloadTables>>, _keep: Vec<Arc<Expert>> },
}

impl ExpertTables<'_> {
    pub fn tables(&self) -> (&ExpertTable, &ExpertTable) {
        match self {
            ExpertTables::Resident(t) => (&t.0, &t.1),
            ExpertTables::Offloaded { guard, .. } => {
                let t = guard.as_ref().expect("таблицы офлоада построены");
                (&t.gate_up, &t.down)
            }
        }
    }
}

pub struct ZcAsyncHandle {
    pub scratch: Arc<crate::moe_zc::DecodeScratch>,
    _router_in: Tensor,
}

pub struct MoeFfn {
    cfg: MoeConfig,
    /// Путь блока в источнике весов — ключи калибровки (`calib::record`).
    prefix: String,
    cache: Option<Arc<ExpertCache>>,
    layer_id: usize,
    /// Таблицы адресов резидентов кэша (слитый декод с экспертами в RAM).
    offload_tables: Mutex<Option<OffloadTables>>,
    /// Таблицы адресов экспертов для device-пути (графовый декод). `None` —
    /// путь неприменим: эксперты не резидентны, не NVFP4 либо без
    /// перемешанной копии.
    dev_tables: Option<(ExpertTable, ExpertTable)>,
    /// `per_expert_scale` на карте — device-путь берёт множитель оттуда.
    per_expert_scale_dev: Option<Tensor>,
    /// `[E, H]` в F32: софтмакс роутера считается в полной точности, иначе
    /// на 512 экспертах порядок top-k пляшет от округления.
    router: Tensor,
    /// Роутер с приписанной строкой sigmoid-гейта shared-эксперта `[E + 1, H]`
    /// F32 — логиты и гейт одним запуском в слитом декоде Qwen-MoE.
    router_gate: Option<Tensor>,
    experts: ExpertStore,
    shared: Option<SharedExpert>,
    device: Device,
    compute: DType,
    zc_pool: Option<Arc<crate::moe_zc::ZcPool>>,
    zc: Arc<crate::moe_zc::ZcSlot>,
    zc_select_bias: std::sync::OnceLock<Tensor>,
}

impl MoeFfn {
    /// Собрать слой из источника весов.
    ///
    /// `prefix` — путь до блока, например `model.layers.0.mlp`. Квантованные
    /// стопки берутся как есть; плотные режутся и, если `quant` — квант-dtype,
    /// квантуются на загрузке ([`QLinear::build`]).
    pub fn load(
        weights: &dyn WeightSource,
        prefix: &str,
        cfg: MoeConfig,
        device: Device,
        compute: DType,
        quant: DType,
    ) -> Result<Self, ModelError> {
        Self::load_inner(weights, prefix, cfg, device, compute, quant, device)
    }

    #[allow(clippy::too_many_arguments)]
    fn load_inner(
        weights: &dyn WeightSource,
        prefix: &str,
        cfg: MoeConfig,
        device: Device,
        compute: DType,
        quant: DType,
        expert_storage: Device,
    ) -> Result<Self, ModelError> {
        let gate_up = Self::load_stack(
            weights,
            &format!("{prefix}.experts.gate_up_proj"),
            cfg.num_experts,
            [if cfg.activation.gated() { 2 } else { 1 } * cfg.moe_intermediate_size, cfg.hidden_size],
            device,
            compute,
            quant,
            expert_storage,
        )?;
        let down = Self::load_stack(
            weights,
            &format!("{prefix}.experts.down_proj"),
            cfg.num_experts,
            [cfg.hidden_size, cfg.moe_intermediate_size],
            device,
            compute,
            quant,
            expert_storage,
        )?;
        let mut me = Self::load_parts(weights, prefix, cfg, device, compute, quant)?;
        let experts: Vec<Expert> = gate_up
            .into_iter()
            .zip(down)
            .map(|(gate_up, down)| Expert { gate_up, down })
            .collect();
        // Перемешанную копию NVFP4-веса строит первое умножение — и кладёт её
        // в default-пул, освобождая исходную в weights-пуле. У резидентной
        // MoE, где за один префилл задействованы ВСЕ эксперты, это переселяет
        // десяток гигабайт из пула в пул: оба остаются зарезервированными, и
        // карта кончается на ровном месте. Строим копию сразу, под загрузкой —
        // тогда она рождается и живёт там же, где исходная.
        if expert_storage == device && device.is_cuda() {
            for e in &experts {
                for l in [&e.gate_up, &e.down] {
                    if let Some(w) = l.quant_weight() {
                        if w.dtype() == DType::NVFP4 {
                            let _ = w.ensure_shuffled();
                        }
                    }
                }
            }
        }
        me.experts = ExpertStore::Resident(experts);
        me.build_dev_tables();
        Ok(me)
    }

    fn load_parts(
        weights: &dyn WeightSource,
        prefix: &str,
        cfg: MoeConfig,
        device: Device,
        compute: DType,
        quant: DType,
    ) -> Result<Self, ModelError> {
        let router_key = cfg.router_key.as_deref().unwrap_or("gate.weight");
        let router = weights
            .tensor(&format!("{prefix}.{router_key}"), device, DType::F32)?;
        let router_width = cfg.ext.router_hidden.unwrap_or(cfg.hidden_size);
        if router.dims() != [cfg.num_experts, router_width] {
            return Err(ModelError::Load(format!(
                "{prefix}.{router_key}: форма {:?}, ожидалась [{}, {}]",
                router.dims(),
                cfg.num_experts,
                router_width
            )));
        }

        let shared = if cfg.shared_intermediate_size > 0 {
            let lin = |name: &str| -> Result<QLinear, ModelError> {
                let key = format!("{prefix}.shared_expert.{name}.weight");
                // В квантованном бандле плотной копии нет — берём готовый вес.
                if let Some(prequant) = weights.quant(&key, device) {
                    return Ok(QLinear::Quant(prequant?));
                }
                let w = weights.tensor(&key, device, weight_dtype(quant, compute))?;
                QLinear::build(w, quant, compute)
            };
            Some(SharedExpert {
                gate: lin("gate_proj")?,
                up: lin("up_proj")?,
                down: lin("down_proj")?,
                router: if cfg.ext.shared_ungated {
                    Tensor::zeros(vec![1usize, cfg.hidden_size], DType::F32, device)
                        .map_err(|e| ModelError::Load(format!("shared expert: {e}")))?
                } else {
                    weights.tensor(&format!("{prefix}.shared_expert_gate.weight"), device, DType::F32)?
                },
            })
        } else {
            None
        };

        let router_gate = match &shared {
            Some(_) if cfg.ext.shared_ungated => None,
            Some(sh) => {
                let g = sh.router.reshape(vec![1usize, cfg.hidden_size])
                    .map_err(|e| ModelError::Load(format!("shared_expert_gate: {e}")))?;
                Some(Tensor::cat(&[&router, &g], 0).map_err(|e| ModelError::Load(format!("роутер с гейтом: {e}")))?)
            }
            None => None,
        };
        Ok(Self {
            prefix: weights.source_key(prefix),
            zc_pool: None,
            zc: crate::moe_zc::ZcSlot::new(),
            zc_select_bias: std::sync::OnceLock::new(),
            offload_tables: Mutex::new(None),
            cfg,
            cache: None,
            layer_id: 0,
            dev_tables: None,
            per_expert_scale_dev: None,
            router,
            router_gate,
            experts: ExpertStore::Resident(Vec::new()),
            shared,
            device,
            compute,
        })
    }

    /// Таблицы адресов экспертов device-пути `(gate_up, down)`, если готовы.
    pub fn dev_tables(&self) -> Option<&(ExpertTable, ExpertTable)> {
        self.dev_tables.as_ref()
    }

    /// Квант-веса shared-эксперта `(gate, up, down)`; `None` — его нет либо
    /// он не квантован.
    pub fn shared_quant(&self) -> Option<(&QuantWeight, &QuantWeight, &QuantWeight)> {
        let sh = self.shared.as_ref()?;
        Some((sh.gate.quant_weight()?, sh.up.quant_weight()?, sh.down.quant_weight()?))
    }

    /// `down` shared-эксперта как слой (для обычного GEMV по строке).
    pub fn shared_down(&self) -> Option<&QLinear> {
        self.shared.as_ref().map(|s| &s.down)
    }

    /// Роутер с приписанной строкой sigmoid-гейта shared-эксперта `[E + 1, H]`.
    pub fn router_with_gate(&self) -> Option<&Tensor> {
        self.router_gate.as_ref()
    }

    /// Готов ли слитый декод Qwen-MoE (`DecoderModel::forward_block_fused_hybrid`):
    /// нативные NVFP4-таблицы экспертов, silu, shared-эксперт с квантованными
    /// весами одного формата (gate и up — общим GEMV), нормированный top-k.
    pub fn fused_qwen_ready(&self) -> bool {
        let Some((g, d)) = &self.dev_tables else { return false };
        if g.is_dense() || d.is_dense() || self.cfg.activation != Activation::Silu || !self.cfg.norm_topk_prob {
            return false;
        }
        if self.cfg.per_expert_scale.is_some() || self.router_gate.is_none() {
            return false;
        }
        match self.shared_quant() {
            Some((sg, su, _)) => sg.dtype() == su.dtype() && matches!(sg.dtype(), DType::NVFP4 | DType::MXFP8),
            None => false,
        }
    }

    /// Эксперты в RAM с кэшем на карте (шаг декода читает top-k на хосте).
    pub fn offloaded(&self) -> bool {
        self.cache.is_some()
    }

    /// Поднять эксперта `id` из RAM в кэш на карте под прогрев. `Ok(false)` —
    /// стопка не в RAM (с диска прогрев стоил бы секунд чтения бандла),
    /// эксперта нет или он уже резидент.
    pub fn warm_one(&self, id: usize) -> Result<bool, ModelError> {
        let (Some(cache), ExpertStore::Resident(all)) = (&self.cache, &self.experts) else {
            return Ok(false);
        };
        if id >= all.len() || cache.contains((self.layer_id, id)) {
            return Ok(false);
        }
        self.resident_expert(id, cache)?;
        Ok(true)
    }

    /// Байт на эксперта стопки в RAM (0 — стопка не в RAM).
    pub fn expert_bytes(&self) -> usize {
        match &self.experts {
            ExpertStore::Resident(all) => all.first().map(|e| e.bytes()).unwrap_or(0),
            ExpertStore::Lazy { .. } => 0,
        }
    }

    pub fn num_experts(&self) -> usize {
        self.cfg.num_experts
    }

    /// Готов ли слитый декод Qwen-MoE с экспертами в RAM: те же требования,
    /// что у [`Self::fused_qwen_ready`], но эксперты — NVFP4 в кэше на карте
    /// (таблицы собираются по резидентам, см. [`Self::fused_expert_tables`]).
    pub fn fused_offload_ready(&self) -> bool {
        if self.cache.is_none() || self.cfg.activation != Activation::Silu || !self.cfg.norm_topk_prob {
            return false;
        }
        if self.cfg.per_expert_scale.is_some() || self.router_gate.is_none() {
            return false;
        }
        let nvfp4_native = synaptix_core::backend::registry::backend_for(self.device)
            .map(|b| b.quant_native(DType::NVFP4, self.device))
            .unwrap_or(false);
        if !nvfp4_native {
            return false;
        }
        let experts_nvfp4 = match &self.experts {
            ExpertStore::Resident(all) => all
                .first()
                .is_some_and(|e| e.gate_up.quant_dtype() == Some(DType::NVFP4) && e.down.quant_dtype() == Some(DType::NVFP4)),
            ExpertStore::Lazy { .. } => false,
        };
        if !experts_nvfp4 {
            return false;
        }
        match self.shared_quant() {
            Some((sg, su, _)) => sg.dtype() == su.dtype() && matches!(sg.dtype(), DType::NVFP4 | DType::MXFP8),
            None => false,
        }
    }

    /// Таблицы экспертов под индексные GEMV слитого декода для выбранных
    /// `idx` (U32 `[k]` на карте). Резидентные эксперты — готовые таблицы;
    /// с кэшем в RAM — top-k читается на хост, промахи поднимаются, адреса
    /// резидентов сверяются с зеркалом и при расхождении таблицы собираются
    /// заново (после прогрева — только чтение top-k).
    pub fn fused_expert_tables(&self, idx: &Tensor) -> Result<ExpertTables<'_>, ModelError> {
        let Some(cache) = &self.cache else {
            return self
                .dev_tables
                .as_ref()
                .map(ExpertTables::Resident)
                .ok_or_else(|| ModelError::Forward("MoE: нет таблиц экспертов".into()));
        };
        use crate::profile::stage;
        let ids: Vec<u32> = stage("moe:topk_read", || {
            idx.to_device(Device::Cpu)
                .and_then(|t| t.to_vec1::<u32>())
                .map_err(|e| ModelError::Forward(format!("MoE: чтение top-k: {e}")))
        })?;
        let ones = vec![1.0f32; ids.len()];
        stage("moe:prefetch", || self.prefetch(&ids, &ones, true));
        let mut keep = Vec::with_capacity(ids.len());
        let mut guard = self
            .offload_tables
            .lock()
            .map_err(|_| ModelError::Forward("MoE: таблицы офлоада отравлены".into()))?;
        let e = self.cfg.num_experts;
        let mut dirty = guard.is_none();
        let mut addrs = match guard.as_ref() {
            Some(t) => t.addrs.clone(),
            None => vec![[0u64; 4]; e],
        };
        let (mut n_gu, mut k_gu, mut n_dn, mut k_dn) = (0usize, 0usize, 0usize, 0usize);
        for &id in &ids {
            let id = id as usize;
            if id >= e {
                return Err(ModelError::Forward(format!("MoE: эксперт {id} вне стопки")));
            }
            let ex = stage("moe:tables_resident", || self.resident_expert(id, cache))?;
            let gu = ex.gate_up.quant_weight().ok_or_else(|| ModelError::Forward("MoE: эксперт без кванта".into()))?;
            let dn = ex.down.quant_weight().ok_or_else(|| ModelError::Forward("MoE: эксперт без кванта".into()))?;
            stage("moe:tables_shuffle", || -> Result<(), ModelError> {
                for w in [gu, dn] {
                    w.ensure_shuffled().map_err(|e| ModelError::Forward(format!("MoE: перемешанная копия: {e}")))?;
                }
                Ok(())
            })?;
            let (gw, gs) = gu.shuffled_addr().ok_or_else(|| ModelError::Forward("MoE: эксперт без перемешанной копии".into()))?;
            let (dw, ds) = dn.shuffled_addr().ok_or_else(|| ModelError::Forward("MoE: эксперт без перемешанной копии".into()))?;
            (n_gu, k_gu, n_dn, k_dn) = (gu.n(), gu.k(), dn.n(), dn.k());
            let want = [gw, gs, dw, ds];
            if addrs[id] != want {
                addrs[id] = want;
                dirty = true;
            }
            keep.push(ex);
        }
        if dirty {
            let _t = stage("moe:tables_build", || ());
            let gu_w: Vec<i64> = addrs.iter().map(|a| a[0] as i64).collect();
            let gu_s: Vec<i64> = addrs.iter().map(|a| a[1] as i64).collect();
            let dn_w: Vec<i64> = addrs.iter().map(|a| a[2] as i64).collect();
            let dn_s: Vec<i64> = addrs.iter().map(|a| a[3] as i64).collect();
            let gate_up = ExpertTable::from_addrs(n_gu, k_gu, self.device, gu_w, gu_s)
                .ok_or_else(|| ModelError::Forward("MoE: таблица gate_up".into()))?;
            let down = ExpertTable::from_addrs(n_dn, k_dn, self.device, dn_w, dn_s)
                .ok_or_else(|| ModelError::Forward("MoE: таблица down".into()))?;
            *guard = Some(OffloadTables { gate_up, down, addrs });
        }
        Ok(ExpertTables::Offloaded { guard, _keep: keep })
    }

    /// Эксперты не материализуются вовсе: роутер и shared expert грузятся как
    /// обычно, а выбранный эксперт читается из [`ExpertSource`] при промахе
    /// кэша. Так модель со 120 миллиардами весов в экспертах не занимает ни
    /// системной памяти, ни памяти карты сверх кэша.
    #[allow(clippy::too_many_arguments)]
    pub fn load_lazy(
        weights: &dyn WeightSource,
        prefix: &str,
        cfg: MoeConfig,
        device: Device,
        compute: DType,
        quant: DType,
        cache: Arc<ExpertCache>,
        layer_id: usize,
        source: Arc<dyn ExpertSource>,
    ) -> Result<Self, ModelError> {
        let count = cfg.num_experts;
        let mut me = Self::load_parts(weights, prefix, cfg, device, compute, quant)?;
        me.experts = ExpertStore::Lazy { source, count };
        me.cache = Some(cache);
        me.layer_id = layer_id;
        Ok(me)
    }

    /// Перевести резидентный слой на ленивых экспертов: эксперты карты
    /// сбрасываются (память уходит пулу), выбранный роутером эксперт дальше
    /// читается из `source` через общий `cache`. Нужно, когда модели целиком
    /// на карте не хватило памяти на ход (длинный префилл): блоки, KV и
    /// сессии остаются те же.
    pub fn make_lazy(&mut self, cache: Arc<ExpertCache>, layer_id: usize, source: Arc<dyn ExpertSource>) {
        let count = self.cfg.num_experts;
        self.experts = ExpertStore::Lazy { source, count };
        self.cache = Some(cache);
        self.layer_id = layer_id;
        self.dev_tables = None;
        *self.offload_tables.lock().unwrap() = None;
    }

    /// Эксперты слоя на устройстве целиком (без кэша).
    pub fn experts_resident(&self) -> bool {
        self.cache.is_none() && matches!(self.experts, ExpertStore::Resident(ref v) if !v.is_empty())
    }

    /// Веса экспертов остаются в системной памяти, а на устройство едет
    /// только выбранное роутером — через общий [`ExpertCache`]. Всё остальное
    /// (роутер, shared expert) резидентно на `device`, как обычно.
    #[allow(clippy::too_many_arguments)]
    pub fn load_offloaded(
        weights: &dyn WeightSource,
        prefix: &str,
        cfg: MoeConfig,
        device: Device,
        compute: DType,
        quant: DType,
        cache: Arc<ExpertCache>,
        layer_id: usize,
    ) -> Result<Self, ModelError> {
        let mut me = Self::load_inner(weights, prefix, cfg, device, compute, quant, Device::Cpu)?;
        me.cache = Some(cache);
        me.layer_id = layer_id;
        Ok(me)
    }

    /// Стопка `[E, N, K]` → по одной матрице на эксперта.
    #[allow(clippy::too_many_arguments)]
    fn load_stack(
        weights: &dyn WeightSource,
        key: &str,
        num_experts: usize,
        want: [usize; 2],
        device: Device,
        compute: DType,
        quant: DType,
        storage: Device,
    ) -> Result<Vec<QLinear>, ModelError> {
        // Квантованный бандл: плотной копии там нет, режем готовые пары.
        if let Some(stack) = weights.quant_stack(key, device) {
            let stack = stack?;
            if stack.len() != num_experts {
                return Err(ModelError::Load(format!(
                    "{key}: {} матриц, а экспертов {num_experts}",
                    stack.len()
                )));
            }
            for (i, w) in stack.iter().enumerate() {
                if (w.n(), w.k()) != (want[0], want[1]) {
                    return Err(ModelError::Load(format!(
                        "{key}: эксперт {i} имеет {}×{}, ожидалось {}×{}",
                        w.n(),
                        w.k(),
                        want[0],
                        want[1]
                    )));
                }
            }
            return stack
                .into_iter()
                .map(|w| {
                    let q = QLinear::Quant(w);
                    if storage == device {
                        Ok(q)
                    } else {
                        q.to_device(storage)
                    }
                })
                .collect();
        }

        // При оффлоаде плотная стопка читается в системную память, а на
        // устройство едет по одной матрице — только чтобы посчитать квант.
        let read_device = if storage == device { device } else { Device::Cpu };
        let dense = weights.tensor(key, read_device, weight_dtype(quant, compute))?;
        if dense.dims() != [num_experts, want[0], want[1]] {
            return Err(ModelError::Load(format!(
                "{key}: форма {:?}, ожидалась [{num_experts}, {}, {}]",
                dense.dims(),
                want[0],
                want[1]
            )));
        }
        (0..num_experts)
            .map(|i| {
                // `narrow` даёт вид со смещением — форму меняем только у
                // уплотнённой копии.
                let w = dense
                    .narrow(0, i, 1)
                    .and_then(|t| t.contiguous())
                    .and_then(|t| t.reshape((want[0], want[1])))
                    .map_err(|e| ModelError::Load(format!("{key}: эксперт {i}: {e}")))?;
                // Срез эксперта 0 (смещение 0) `contiguous()` отдаёт видом на
                // всю стопку — плотный эксперт держал бы её живой рядом с
                // поштучными копиями (веса экспертов вдвое). Своё хранилище.
                let w = if std::sync::Arc::ptr_eq(&w.storage_arc(), &dense.storage_arc()) {
                    let mut own = Tensor::empty_uninit(w.dims().to_vec(), w.dtype(), w.device())
                        .map_err(|e| ModelError::Load(format!("{key}: эксперт {i}: {e}")))?;
                    own.copy_from(&w).map_err(|e| ModelError::Load(format!("{key}: эксперт {i}: {e}")))?;
                    own
                } else {
                    w
                };
                let w = if quant.is_quantized() && w.device() != device {
                    w.to_device(device).map_err(|e| ModelError::Load(e.to_string()))?
                } else {
                    w
                };
                let q = QLinear::build(w, quant, compute)?;
                if storage == device {
                    Ok(q)
                } else {
                    q.to_device(storage)
                }
            })
            .collect()
    }

    pub fn config(&self) -> &MoeConfig {
        &self.cfg
    }

    /// Строит таблицы адресов экспертов и device-копию `per_expert_scale`.
    /// Без них слой считается обычным путём (через хост).
    fn build_dev_tables(&mut self) {
        let ExpertStore::Resident(all) = &self.experts else { return };
        if all.is_empty() || self.cache.is_some() {
            return;
        }
        let gate_up: Vec<&QuantWeight> = all.iter().filter_map(|e| e.gate_up.quant_weight()).collect();
        let down: Vec<&QuantWeight> = all.iter().filter_map(|e| e.down.quant_weight()).collect();
        if gate_up.len() != all.len() || down.len() != all.len() {
            // Плотные BF16/F16-эксперты: таблица адресов их матриц — шаг
            // декода MoE тогда целиком на карте (индексный GEMV по таблице)
            // и захватывается CUDA-графом.
            let dense = |f: fn(&Expert) -> &QLinear| -> Option<Vec<Tensor>> {
                all.iter()
                    .map(|e| match f(e) {
                        QLinear::Dense(l) => Some(l.weight()),
                        _ => None,
                    })
                    .collect()
            };
            if !self.device.is_cuda() || plain_tables_off() {
                return;
            }
            let (Some(g), Some(d)) = (dense(|e| &e.gate_up), dense(|e| &e.down)) else { return };
            let gr: Vec<&Tensor> = g.iter().collect();
            let dr: Vec<&Tensor> = d.iter().collect();
            if let Some(t) = ExpertTable::build_plain(&gr).zip(ExpertTable::build_plain(&dr)) {
                self.dev_tables = Some(t);
                self.per_expert_scale_dev = self
                    .cfg
                    .per_expert_scale
                    .as_ref()
                    .and_then(|v| Tensor::from_vec(v.clone(), vec![v.len(), 1usize], self.device).ok());
            }
            return;
        }
        // NVFP4 по перемешанным копиям — только с FP4 MMA (Blackwell). Иначе
        // портируемая таблица: любой квант-формат, плотная активация.
        let nvfp4_native = synaptix_core::backend::registry::backend_for(self.device)
            .map(|b| b.quant_native(DType::NVFP4, self.device))
            .unwrap_or(false);
        let native = if nvfp4_native {
            ExpertTable::build(&gate_up).zip(ExpertTable::build(&down))
        } else {
            None
        };
        let Some((gu, dn)) = native
            .or_else(|| ExpertTable::build_dense(&gate_up).zip(ExpertTable::build_dense(&down)))
        else {
            return;
        };
        // Таблицей `[E, 1]`, а не вектором: выбор идёт `embed_gather`'ом —
        // это device-ядро. `index_select` не годится, он тащит индексы на
        // хост, а под захватом графа выгрузок быть не может.
        let scale = match self.cfg.per_expert_scale.as_ref() {
            Some(v) => Tensor::from_vec(v.clone(), vec![v.len(), 1usize], self.device).ok(),
            None => None,
        };
        self.dev_tables = Some((gu, dn));
        self.per_expert_scale_dev = scale;
    }

    /// Готов ли слой считаться без единой выгрузки на хост (условие захвата
    /// CUDA-графа).
    pub fn dev_path_ready(&self) -> bool {
        self.dev_tables.is_some()
            && (self.cfg.norm_topk_prob || self.plain_softmax_routing())
            && (self.cfg.per_expert_scale.is_none() == self.per_expert_scale_dev.is_none())
    }

    /// Роутер — softmax по ВСЕМ экспертам без нормировки top-k и без
    /// поправок (Qwen2-MoE, DeepSeek-V2): вес эксперта — его доля в общей
    /// softmax.
    fn plain_softmax_routing(&self) -> bool {
        // `SYN_MOE_PLAIN_DEV=0` — прежняя хост-маршрутизация (сверка путей).
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("SYN_MOE_PLAIN_DEV").as_deref() != Ok("0"))
            && !self.cfg.norm_topk_prob
            && !self.cfg.ext.sigmoid_scoring
            && self.cfg.ext.select_bias.is_none()
            && self.cfg.ext.routed_scale <= 0.0
    }

    /// Готов ли слитый device-путь ([`Self::forward_dev_fused`]): всё, что
    /// нужно [`Self::dev_path_ready`], плюс gelu_tanh-активация — только её
    /// умеет ядро geglu+квант.
    pub fn fused_ready(&self) -> bool {
        self.dev_path_ready()
            && self.shared.is_none()
            && self.cfg.activation == Activation::GeluTanh
            && self.dev_tables.as_ref().is_some_and(|(g, d)| !g.is_dense() && !d.is_dense())
    }

    /// Годен ли слитый путь без FP4 MMA ([`Self::forward_experts_fused_dense`]):
    /// портируемые таблицы экспертов и gelu_tanh.
    pub fn fused_dense_ready(&self) -> bool {
        self.dev_path_ready()
            && self.shared.is_none()
            && self.cfg.activation == Activation::GeluTanh
            && self.dev_tables.as_ref().is_some_and(|(g, d)| g.is_dense() && d.is_dense())
    }

    /// Эксперты слитого декода на картах без FP4 MMA, тремя ядрами:
    /// индексный GEMV gate|up над bf16-строкой, geglu (bf16), индексный GEMV
    /// down с взвешенной f32-суммой в `acc`. Как [`Self::forward_experts_fused`],
    /// но вход — плотная строка `[1, H]`, а не NVFP4-пара.
    pub fn forward_experts_fused_dense(
        &self,
        x: &Tensor,
        idx: &Tensor,
        w: &Tensor,
        acc: &mut Tensor,
    ) -> Result<(), ModelError> {
        let Some((gate_up, down)) = &self.dev_tables else {
            return Err(ModelError::Forward("MoE: device-путь не готов".into()));
        };
        if !gate_up.is_dense() || !down.is_dense() || self.cfg.activation != Activation::GeluTanh {
            return Err(ModelError::Forward("MoE: плотный слитый путь — портируемые таблицы и gelu_tanh".into()));
        }
        let ferr = |e: SynError| ModelError::Forward(format!("MoE слитый путь (bf16): {e}"));
        let k = self.cfg.num_experts_per_tok;
        let i = self.cfg.moe_intermediate_size;
        let gu = gate_up.gemv_indexed_dense(idx, x, false).map_err(ferr)?;
        let (h, _) = Tensor::dec_geglu((&gu, 0), (&gu, i), 2 * i, k, i, false, None).map_err(ferr)?;
        down.gemv_indexed_dense_acc(idx, &h, true, w, acc).map_err(ferr)
    }

    /// Вес роутера F32 `[E, H]` — для счёта логитов чужим запуском (хвост
    /// группового GEMV плотного MLP в слитом декоде).
    pub fn router_weight(&self) -> &Tensor {
        &self.router
    }

    /// `per_expert_scale` на карте (F32 `[E, 1]`), если есть.
    pub fn per_expert_scale_dev(&self) -> Option<&Tensor> {
        self.per_expert_scale_dev.as_ref()
    }

    pub fn top_k(&self) -> usize {
        self.cfg.num_experts_per_tok
    }

    /// Эксперты слитого декода тремя ядрами: индексный GEMV gate/up, geglu с
    /// квантом, индексный GEMV down со взвешенной f32-суммой в `acc`.
    /// `x` — NVFP4-пара входа экспертов (одна строка); `idx`/`w` — выбор
    /// роутера (U32[k], F32[k]); `acc` — F32 `[H]`, уже обнулён. После вызова
    /// `acc = Σ w_p · expert_p(x)` — ещё БЕЗ пост-нормы MoE-ветки.
    pub fn forward_experts_fused(
        &self,
        x: (&Tensor, &Tensor),
        idx: &Tensor,
        w: &Tensor,
        acc: &mut Tensor,
    ) -> Result<(), ModelError> {
        let Some((gate_up, down)) = &self.dev_tables else {
            return Err(ModelError::Forward("MoE: device-путь не готов".into()));
        };
        if self.cfg.activation != Activation::GeluTanh {
            return Err(ModelError::Forward("MoE: слитый путь только для gelu_tanh".into()));
        }
        let ferr = |e: SynError| ModelError::Forward(format!("MoE слитый путь: {e}"));
        let k = self.cfg.num_experts_per_tok;
        let i = self.cfg.moe_intermediate_size;
        let gu = gate_up
            .gemv_indexed_rows(idx, x.0, x.1, false, DType::F16)
            .map_err(ferr)?;
        let (hp, hs, _) =
            Tensor::dec_geglu_quant_nvfp4((&gu, 0), (&gu, i), 2 * i, k, i, false, None).map_err(ferr)?;
        down.gemv_indexed_accumulate(idx, &hp, &hs, true, w, acc).map_err(ferr)?;
        Ok(())
    }

    /// Шаг MoE ЦЕЛИКОМ на карте: роутер, top-k, выбор экспертов и их счёт — ни
    /// одной синхронизации с хостом, поэтому вызов захватывается CUDA-графом.
    ///
    /// Только для одного токена (`x: [1, H]`): именно так выглядит декод, а
    /// префилл идёт обычным путём, где хост дешевле.
    pub fn forward_dev(
        &self,
        x: &Tensor,
        router_in: Option<&Tensor>,
    ) -> Result<Tensor, ModelError> {
        let Some((gate_up, down)) = &self.dev_tables else {
            return Err(ModelError::Forward("MoE: device-путь не готов".into()));
        };
        if x.rank() != 2 || x.dims()[0] != 1 || x.dims()[1] != self.cfg.hidden_size {
            return Err(ModelError::Forward(format!(
                "MoE device-путь: вход {:?}, ожидался [1, {}]",
                x.dims(),
                self.cfg.hidden_size
            )));
        }
        let k = self.cfg.num_experts_per_tok;
        let ferr = |e: SynError| ModelError::Forward(format!("MoE device-путь: {e}"));

        // Роутер: логиты в F32, top-k на карте. Софтмакс по k выбранным
        // логитам — это и есть общая софтмакс, делённая на сумму top-k.
        let routed = router_in.unwrap_or(x);
        let logits = routed
            .to_dtype(DType::F32)
            .and_then(|t| t.linear(&self.router))
            .map_err(ferr)?;
        // Без нормировки top-k вес — доля в softmax по всем экспертам:
        // top-k по вероятностям выбирает тех же, что по логитам.
        let (mut w, idx) = if self.cfg.norm_topk_prob {
            let (vals, idx) = logits.topk_rows(k).map_err(ferr)?;
            (softmax_dim(&vals, 1).map_err(ferr)?, idx)
        } else {
            softmax_dim(&logits, 1).and_then(|p| p.topk_rows(k)).map_err(ferr)?
        };
        let idx_flat = idx.reshape(vec![k]).and_then(|t| t.contiguous()).map_err(ferr)?;
        if let Some(scale) = &self.per_expert_scale_dev {
            let g = scale
                .embed_gather(&idx_flat)
                .and_then(|t| t.reshape(vec![1usize, k]))
                .map_err(ferr)?;
            w = w.mul(&g).map_err(ferr)?;
        }

        // Эксперты: два пакетных GEMV с выбором веса по device-индексу.
        // Плотные эксперты читают активацию в своём типе (тип счёта модели).
        let act = |t: &Tensor, plain: bool| -> Result<Tensor, ModelError> {
            if plain {
                if t.dtype() == self.compute { Ok(t.clone()) } else { t.to_dtype(self.compute).map_err(ferr) }
            } else if matches!(t.dtype(), DType::F16 | DType::BF16) {
                Ok(t.clone())
            } else {
                to_f16(t)
            }
        };
        let gu = if gate_up.is_dense() {
            let xa = act(x, gate_up.is_plain())?;
            gate_up.gemv_indexed_dense(&idx_flat, &xa, false).map_err(ferr)?
        } else {
            let (px, sx) = x.nvfp4_quantize_act().map_err(ferr)?;
            gate_up.gemv_indexed(&idx_flat, &px, &sx, false).map_err(ferr)?
        };
        let h = self.swiglu(&gu)?;
        let parts = if down.is_dense() {
            let h = act(&h, down.is_plain())?;
            down.gemv_indexed_dense(&idx_flat, &h, true).map_err(ferr)?
        } else {
            let h = if h.dtype() == DType::F16 { h } else { to_f16(&h)? };
            let (ph, sh) = h.nvfp4_quantize_act().map_err(ferr)?;
            down.gemv_indexed(&idx_flat, &ph, &sh, true).map_err(ferr)?
        };

        // Взвешивание и сумма по k — тоже на карте.
        let wcol = w
            .reshape(vec![k, 1usize])
            .and_then(|t| t.to_dtype(parts.dtype()))
            .map_err(ferr)?;
        let mixed = parts.broadcast_mul(&wcol).map_err(ferr)?;
        let out = mixed
            .sum([0usize])
            .and_then(|t| t.reshape(vec![1usize, self.cfg.hidden_size]))
            .map_err(ferr)?;
        let out = self.to_compute(out)?;
        // Shared-эксперт (Qwen-MoE): те же device-операции, что у обычного
        // пути, — ни одной синхронизации с хостом, граф его захватывает.
        match &self.shared {
            Some(shared) => {
                let s = self.shared_forward(shared, x)?;
                let s = if s.dtype() == out.dtype() { s } else { s.to_dtype(out.dtype()).map_err(ferr)? };
                out.add(&s).map_err(|e| ModelError::Forward(format!("MoE device-путь: shared expert: {e}")))
            }
            None => Ok(out),
        }
    }

    /// Сколько байт весов держит слой — для планирования оффлоада блоков.
    /// Ленивые эксперты (кэш) веса блока не занимают.
    pub fn bytes(&self) -> usize {
        let experts = match &self.experts {
            ExpertStore::Resident(v) => v.iter().map(|e| e.bytes()).sum(),
            ExpertStore::Lazy { .. } => 0,
        };
        let router = self.router.dtype().bytes_for_numel(self.router.numel());
        let shared = self.shared.as_ref().map_or(0, |s| {
            s.gate.bytes() + s.up.bytes() + s.down.bytes()
        });
        experts + router + shared
    }

    /// Кого позвать для каждого токена.
    ///
    /// Возвращает по `k` пар `(эксперт, вес)` на токен, плоско: слот `s`
    /// токена `t` лежит в позиции `t * k + s`. Логиты считаются на устройстве,
    /// а выбор top-k — на хосте: сортировка 512 чисел на токен ядром пока не
    /// оформлена, и для decode (`T = 1`) это ровно один D2H на 2 КБ.
    /// Роутер с sigmoid-оценкой: выбор top-k по `σ(логит) + bias`, вес —
    /// `σ` выбранного, делённая на сумму выбранных, и общий множитель.
    fn route_sigmoid(&self, logits: &[f32], t: usize) -> Result<(Vec<u32>, Vec<f32>), ModelError> {
        let e = self.cfg.num_experts;
        let k = self.cfg.num_experts_per_tok;
        let bias = self.cfg.ext.select_bias.as_deref();
        let scale = if self.cfg.ext.routed_scale > 0.0 { self.cfg.ext.routed_scale } else { 1.0 };
        let mut experts = vec![0u32; t * k];
        let mut weights = vec![0f32; t * k];
        experts.par_chunks_mut(k).zip(weights.par_chunks_mut(k)).enumerate().for_each(|(i, (ex, w))| {
            let s: Vec<f32> = logits[i * e..(i + 1) * e].iter().map(|l| 1.0 / (1.0 + (-l).exp())).collect();
            let score = |j: u32| s[j as usize] + bias.map(|b| b[j as usize]).unwrap_or(0.0);
            let mut order: Vec<u32> = (0..e as u32).collect();
            order.select_nth_unstable_by(k - 1, |a, b| score(*b).partial_cmp(&score(*a)).unwrap_or(std::cmp::Ordering::Equal));
            let top = &mut order[..k];
            top.sort_unstable_by(|a, b| score(*b).partial_cmp(&score(*a)).unwrap_or(std::cmp::Ordering::Equal));
            let denom: f32 = top.iter().map(|j| s[*j as usize]).sum::<f32>() + 1e-20;
            for (slot, j) in top.iter().enumerate() {
                ex[slot] = *j;
                w[slot] = s[*j as usize] / denom * scale;
            }
        });
        self.scale_per_expert(&experts, &mut weights);
        Ok((experts, weights))
    }

    /// `act(gate)·up` активации слоя (без слитых ядер кванта).
    fn act_mul(&self, gate: &Tensor, up: &Tensor) -> Result<Tensor, ModelError> {
        let ferr = |e: SynError| ModelError::Forward(format!("MoE: активация: {e}"));
        match self.cfg.activation {
            Activation::GeluTanh => gate.gelu_tanh().and_then(|g| g.mul(up)).map_err(ferr),
            Activation::Silu => match gate.silu_and_mul(up) {
                Ok(h) => Ok(h),
                Err(_) => gate.silu().and_then(|g| g.mul(up)).map_err(ferr),
            },
            Activation::SwigluOai => {
                let lim = Activation::SWIGLU_OAI_LIMIT;
                let g = gate.clamp(-3.0e4, lim).map_err(ferr)?;
                let glu = g.mul_scalar(Activation::SWIGLU_OAI_ALPHA).and_then(|a| a.sigmoid()).and_then(|sg| sg.mul(&g)).map_err(ferr)?;
                up.clamp(-lim, lim).and_then(|u| u.add_scalar(1.0)).and_then(|u| u.mul(&glu)).map_err(ferr)
            }
            Activation::SiluClamp(lim) => {
                let lim = lim as f32;
                let g = gate.clamp(-3.0e38, lim).map_err(ferr)?;
                let u = up.clamp(-lim, lim).map_err(ferr)?;
                match g.silu_and_mul(&u) {
                    Ok(h) => Ok(h),
                    Err(_) => g.silu().and_then(|g| g.mul(&u)).map_err(ferr),
                }
            }
            Activation::Relu2Clamp(_) => Err(ModelError::Forward("MoE: у relu²-эксперта нет гейта (act_mul)".into())),
        }
    }

    fn route(&self, x: &Tensor) -> Result<(Vec<u32>, Vec<f32>), ModelError> {
        let t = x.dims()[0];
        let e = self.cfg.num_experts;
        let k = self.cfg.num_experts_per_tok;
        let logits = x
            .to_dtype(DType::F32)
            .and_then(|xf| xf.linear(&self.router))
            .map_err(|err| ModelError::Forward(format!("роутер MoE: {err}")))?;

        if self.cfg.ext.sigmoid_scoring {
            return self.route_sigmoid(&to_host_f32(&logits)?, t);
        }

        // Выбор top-k считает карта: на хост тогда уезжают k пар «эксперт,
        // логит» вместо всей строки из сотен логитов. Нормировка без
        // `norm_topk_prob` требует суммы по всем экспертам, поэтому там
        // остаётся прежний путь.
        if self.cfg.norm_topk_prob {
            if let Ok((vals, idx)) = logits.topk_rows(k) {
                let host_vals = to_host_f32(&vals)?;
                let host_idx = idx
                    .to_device(Device::Cpu)
                    .and_then(|t| t.flatten_all())
                    .and_then(|t| t.to_vec1::<u32>())
                    .map_err(|err| ModelError::Forward(format!("роутер MoE: индексы: {err}")))?;
                let mut experts = vec![0u32; t * k];
                let mut weights = vec![0f32; t * k];
                for i in 0..t {
                    let row = &host_vals[i * k..(i + 1) * k];
                    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f32> = row.iter().map(|v| (v - max).exp()).collect();
                    let denom: f32 = exps.iter().sum();
                    for s in 0..k {
                        experts[i * k + s] = host_idx[i * k + s];
                        weights[i * k + s] = exps[s] / denom;
                    }
                }
                self.scale_per_expert(&experts, &mut weights);
                return Ok((experts, weights));
            }
        }

        let logits = to_host_f32(&logits)?;

        let mut experts = vec![0u32; t * k];
        let mut weights = vec![0f32; t * k];
        // Выбор top-k по строкам независим, а строк на префилле тысячи:
        // последовательный проход по сотням логитов на токен стоил четверть
        // времени всей MoE.
        let norm_topk = self.cfg.norm_topk_prob;
        experts
            .par_chunks_mut(k)
            .zip(weights.par_chunks_mut(k))
            .enumerate()
            .for_each(|(i, (experts, weights))| {
                let row = &logits[i * e..(i + 1) * e];
                let mut order: Vec<u32> = (0..e as u32).collect();
                // Полной сортировки не нужно — важны только k первых.
                order.select_nth_unstable_by(k - 1, |a, b| {
                    row[*b as usize]
                        .partial_cmp(&row[*a as usize])
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                let top = &mut order[..k];
                top.sort_unstable_by(|a, b| {
                    row[*b as usize]
                        .partial_cmp(&row[*a as usize])
                        .unwrap_or(std::cmp::Ordering::Equal)
                });

                // softmax по k выбранным логитам — это и есть общая softmax,
                // поделённая на сумму top-k. Без нормировки делим на сумму по
                // всем экспертам.
                let max = top.iter().map(|j| row[*j as usize]).fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = top.iter().map(|j| (row[*j as usize] - max).exp()).collect();
                let denom: f32 = if norm_topk {
                    exps.iter().sum()
                } else {
                    row.iter().map(|v| (v - max).exp()).sum()
                };
                for (s, (idx, ex)) in top.iter().zip(exps.iter()).enumerate() {
                    experts[s] = *idx;
                    weights[s] = ex / denom;
                }
            });
        self.scale_per_expert(&experts, &mut weights);
        Ok((experts, weights))
    }

    pub fn attach_zc(&mut self, pool: Arc<crate::moe_zc::ZcPool>) {
        self.zc = pool.register_slot();
        self.zc_pool = Some(pool);
    }

    pub fn zc_prefetch(&self, x: &Tensor) -> Result<(), ModelError> {
        let (kpf, budget) = zc_prefetch_cfg();
        if kpf == 0 {
            return Ok(());
        }
        let Some(pool) = &self.zc_pool else { return Ok(()) };
        if x.rank() != 2 || x.dims()[0] > 4 || !matches!(x.dtype(), DType::F16 | DType::BF16) || !x.is_contiguous() || self.router.dtype() != DType::F32 {
            return Ok(());
        }
        let guard = self.zc.layer.lock().map_err(|_| ModelError::Forward("zero-copy: состояние отравлено".into()))?;
        let Some(layer) = guard.as_ref() else { return Ok(()) };
        layer.prefetch(pool, &self.router, x, kpf, budget * x.dims()[0])
    }

    pub fn zc_built(&self) -> bool {
        self.zc.layer.lock().map(|g| g.is_some()).unwrap_or(false)
    }

    pub fn zc_host_flags() -> bool {
        zc_check() || zc_prefetch_cfg().0 > 0 || std::env::var("SYN_ZC_SYNC").as_deref() == Ok("1")
    }

    pub fn zc_release(&self) {
        self.zc.release();
    }

    pub fn zc_stats(&self) -> Option<(u64, u64, usize)> {
        let g = self.zc.layer.lock().ok()?;
        g.as_ref().map(|l| {
            let (h, p) = l.stats();
            (h, p, l.slots())
        })
    }

    fn forward_zc_prefill(&self, x: &Tensor, experts: &[u32], weights: &[f32]) -> Result<Option<Tensor>, ModelError> {
        use crate::profile::stage;
        let Some(pool) = &self.zc_pool else { return Ok(None) };
        let guard = self.zc.layer.lock().map_err(|_| ModelError::Forward("zero-copy: состояние отравлено".into()))?;
        let Some(layer) = guard.as_ref() else { return Ok(None) };
        if layer.is_shuffled() || !matches!(x.dtype(), DType::F16 | DType::BF16) || moe_grouped_dense_off() {
            return Ok(None);
        }
        let ferr = |e: SynError| ModelError::Forward(format!("MoE zero-copy префилл: {e}"));
        let t = x.dims()[0];
        let k = self.cfg.num_experts_per_tok;
        let mut order: Vec<u32> = (0..(t * k) as u32).collect();
        order.sort_unstable_by_key(|p| (experts[*p as usize], *p));
        // Сегменты по экспертам: (эксперт, начало, конец) в `order`.
        let mut segs: Vec<(u32, usize, usize)> = Vec::new();
        let mut i = 0usize;
        while i < order.len() {
            let e = experts[order[i] as usize];
            let mut j = i + 1;
            while j < order.len() && experts[order[j] as usize] == e {
                j += 1;
            }
            segs.push((e, i, j));
            i = j;
        }
        let rows_all: Vec<u32> = order.iter().map(|p| *p / k as u32).collect();
        let xc = if x.is_contiguous() { x.clone() } else { x.contiguous().map_err(ferr)? };
        let fp8 = !moe_fp8_off();
        let mut parts: Vec<Tensor> = Vec::new();
        let mut reordered: Vec<u32> = Vec::with_capacity(order.len());
        layer.prefill_pipelined(pool, &segs, &rows_all, |g, gu_t, dn_t, row_idx, segments| {
            for s in g {
                reordered.extend_from_slice(&order[s.1..s.2]);
            }
            let gu = stage("moe:gg_gate_up", || gu_t.gemm_grouped_dense_rows(&xc, Some(row_idx), segments, fp8)).map_err(ferr)?;
            let h = self.swiglu(&gu)?;
            let h = if h.is_contiguous() { h } else { h.contiguous().map_err(ferr)? };
            parts.push(stage("moe:gg_down", || dn_t.gemm_grouped_dense_rows(&h, None, segments, fp8)).map_err(ferr)?);
            Ok(())
        })?;
        drop(guard);
        let parts = if parts.len() == 1 {
            parts.pop().expect("одна группа")
        } else {
            let refs: Vec<&Tensor> = parts.iter().collect();
            Tensor::cat(&refs, 0).map_err(ferr)?
        };
        let parts = if parts.dtype() == self.compute { parts } else { self.to_compute(parts)? };
        self.mix_back(parts, &reordered, weights, t, x).map(Some)
    }

    /// Шаг MoE на 1–4 токена целиком на карте: роутер, top-k, softmax,
    /// индексные GEMV по таблице (слот VRAM или блоб в закреплённой RAM).
    /// `None` — путь неприменим (нет пула, формат не одноблобный, зеркало
    /// не готово) — считать прежним.
    fn forward_zc(&self, x: &Tensor, router_in: Option<&Tensor>) -> Result<Option<Tensor>, ModelError> {
        let Some(pool) = &self.zc_pool else { return Ok(None) };
        let ExpertStore::Lazy { source, count } = &self.experts else { return Ok(None) };
        // Sigmoid-роутер (Hy4: σ, поправка выбора, нормировка, масштаб) — свой
        // выбор на карте ниже; softmax — прежний. Активация — SiLU или SiLU с
        // ограничением (`act_mul`).
        let sigmoid = self.cfg.ext.sigmoid_scoring;
        if (!self.cfg.norm_topk_prob && !sigmoid)
            || self.cfg.per_expert_scale.is_some()
            || !matches!(self.cfg.activation, Activation::Silu | Activation::SiluClamp(_) | Activation::Relu2Clamp(_))
        {
            return Ok(None);
        }
        let mut guard = self.zc.layer.lock().map_err(|_| ModelError::Forward("zero-copy: состояние отравлено".into()))?;
        if guard.is_none() {
            if synaptix_core::device::cuda::graph_capturing() {
                return Err(ModelError::Forward("MoE zero-copy: сборка слоя под захватом CUDA-графа запрещена".into()));
            }
            if pool.slots_per_layer().min(*count) < pool.min_slots().min(*count) {
                return Ok(None);
            }
            let tries = self.zc.retry.fetch_add(1, Ordering::Relaxed);
            if tries % 64 != 0 {
                return Ok(None);
            }
            let probe = source.fetch(self.layer_id, 0, Device::Cpu)?;
            let (Some(gq), Some(dq)) = (probe.0.quant_weight(), probe.1.quant_weight()) else { return Ok(None) };
            let dtype = gq.dtype();
            if !crate::moe_zc::zc_format(dtype) || dq.dtype() != dtype {
                return Ok(None);
            }
            let seed = self.zc.seed.lock().ok().map(|s| s.clone()).filter(|s| s.len() == *count);
            let built = crate::moe_zc::ZcLayer::build(
                source.as_ref(),
                self.layer_id,
                *count,
                dtype,
                (gq.n(), gq.k()),
                (dq.n(), dq.k()),
                pool,
                seed.as_deref(),
            )?;
            match built {
                Some(l) => self.zc.store_layer(&mut guard, l),
                None => return Ok(None),
            }
        }
        let layer = guard.as_mut().expect("собран выше");

        let ferr = |e: SynError| ModelError::Forward(format!("MoE zero-copy: {e}"));
        let t = x.dims()[0];
        let k = self.cfg.num_experts_per_tok;
        let h = self.cfg.hidden_size;
        let xa = if matches!(x.dtype(), DType::F16 | DType::BF16) { x.clone() } else { to_f16(x)? };
        let xa = if xa.is_contiguous() { xa } else { xa.contiguous().map_err(ferr)? };
        // Роутер, top-k, softmax и кэш экспертов — одной пачкой ядер (F16/BF16-вход);
        // иначе выбор считается тензорными операциями.
        let routed_on_dev = !sigmoid && router_in.is_none() && matches!(xa.dtype(), DType::F16 | DType::BF16) && self.router.dtype() == DType::F32 && self.router.is_contiguous() && self.cfg.num_experts <= 1024 && k <= 64 && h % 4 == 0;
        let (idx, w, gu_t, dn_t, iota) = if routed_on_dev {
            let idx = Tensor::empty_uninit(vec![t * k], DType::U32, self.device).map_err(ferr)?;
            let w = Tensor::empty_uninit(vec![t * k], DType::F32, self.device).map_err(ferr)?;
            let (gu_t, dn_t, iota) = layer.stage_routed(pool, &idx, Some((&self.router, &xa, &w)))?;
            (idx, w, gu_t, dn_t, iota)
        } else if sigmoid {
            // Как `route_sigmoid`, но на карте: выбор по σ + поправка, веса —
            // σ выбранных, нормированные, × масштаб.
            let r = router_in.unwrap_or(&xa);
            let rh = r.dims()[1];
            let scale = if self.cfg.ext.routed_scale > 0.0 { self.cfg.ext.routed_scale } else { 1.0 };
            let bias_t: Option<Tensor> = match &self.cfg.ext.select_bias {
                Some(b) => Some(match self.zc_select_bias.get() {
                    Some(t) => t.clone(),
                    None => {
                        if synaptix_core::device::cuda::graph_capturing() {
                            return Err(ModelError::Forward("MoE zero-copy: кэш select_bias под захватом CUDA-графа запрещён".into()));
                        }
                        let t = Tensor::from_vec(b.clone(), vec![b.len()], self.device).map_err(ferr)?;
                        let _ = self.zc_select_bias.set(t.clone());
                        t
                    }
                }),
                None => None,
            };
            let fused_sig = matches!(r.dtype(), DType::F16 | DType::BF16)
                && r.is_contiguous()
                && self.router.dtype() == DType::F32
                && self.router.is_contiguous()
                && self.cfg.num_experts <= 1024
                && k <= 64
                && rh % 4 == 0;
            if fused_sig {
                let idx = Tensor::empty_uninit(vec![t * k], DType::U32, self.device).map_err(ferr)?;
                let w = Tensor::empty_uninit(vec![t * k], DType::F32, self.device).map_err(ferr)?;
                let (gu_t, dn_t, iota) = layer.stage_routed_sigmoid(pool, &idx, &self.router, r, &w, bias_t.as_ref(), scale)?;
                (idx, w, gu_t, dn_t, iota)
            } else {
                let s = r.to_dtype(DType::F32).and_then(|rf| rf.linear(&self.router)).and_then(|l| l.sigmoid()).map_err(ferr)?;
                let (sel, idx) = match &bias_t {
                    Some(bias) => {
                        let choice = s.broadcast_add(&bias.reshape(vec![1, bias.numel()]).map_err(ferr)?).map_err(ferr)?;
                        let (vals, idx) = choice.topk_rows(k).map_err(ferr)?;
                        let flat = idx.flatten_all().and_then(|i| i.contiguous()).map_err(ferr)?;
                        let picked = bias.index_select(0, &flat).and_then(|p| p.reshape(vec![t, k])).map_err(ferr)?;
                        (vals.sub(&picked).map_err(ferr)?, idx)
                    }
                    None => {
                        let (vals, idx) = s.topk_rows(k).map_err(ferr)?;
                        (vals, idx)
                    }
                };
                let w = sel
                    .sum_keepdim(1)
                    .and_then(|d| d.add_scalar(1e-20))
                    .and_then(|d| sel.broadcast_div(&d))
                    .and_then(|w| w.mul_scalar(scale))
                    .map_err(ferr)?;
                let idx = idx.flatten_all().and_then(|t| t.contiguous()).map_err(ferr)?;
                let w = w.flatten_all().and_then(|t| t.contiguous()).map_err(ferr)?;
                let (gu_t, dn_t, iota) = layer.stage(pool, &idx)?;
                (idx, w, gu_t, dn_t, iota)
            }
        } else {
            let logits = x.to_dtype(DType::F32).and_then(|xf| xf.linear(&self.router)).map_err(ferr)?;
            let (vals, idx) = logits.topk_rows(k).map_err(ferr)?;
            let w = vals
                .max_keepdim(1)
                .and_then(|m| vals.broadcast_sub(&m))
                .and_then(|d| d.exp())
                .and_then(|e| e.sum_keepdim(1).and_then(|s| e.broadcast_div(&s)))
                .map_err(ferr)?;
            let idx = idx.flatten_all().and_then(|t| t.contiguous()).map_err(ferr)?;
            let w = w.flatten_all().and_then(|t| t.contiguous()).map_err(ferr)?;
            let (gu_t, dn_t, iota) = layer.stage(pool, &idx)?;
            (idx, w, gu_t, dn_t, iota)
        };
        let _ = &idx;
        let x_rows = if t == 1 {
            xa
        } else {
            // Индексы строк пар — постоянный тензор: загрузка с хоста на каждом
            // шаге не ложится в CUDA-граф (и стоила лишний H2D).
            static ROWS: std::sync::OnceLock<Mutex<std::collections::HashMap<(Device, usize, usize), Tensor>>> = std::sync::OnceLock::new();
            let rows = {
                let mut g = ROWS.get_or_init(|| Mutex::new(Default::default())).lock().map_err(|_| ModelError::Forward("zero-copy: строки пар отравлены".into()))?;
                match g.get(&(self.device, t, k)) {
                    Some(r) => r.clone(),
                    None => {
                        if synaptix_core::device::cuda::graph_capturing() {
                            return Err(ModelError::Forward("MoE zero-copy: кэш строк пар под захватом CUDA-графа запрещён".into()));
                        }
                        let rows: Vec<u32> = (0..t * k).map(|p| (p / k) as u32).collect();
                        let r = Tensor::from_vec::<_, u32>(rows, vec![t * k], self.device).map_err(ferr)?;
                        g.insert((self.device, t, k), r.clone());
                        r
                    }
                }
            };
            take_rows(&xa, &rows)?
        };
        let rows = if !gu_t.is_dense() && !dn_t.is_dense() {
            // Blackwell FP4 Tensor Core zero-copy (`mma.sync` + слитый silu_mul_quant_nvfp4)!
            let x_f16 = if x_rows.dtype() == DType::F16 { x_rows } else { to_f16(&x_rows)? };
            let (px, sx) = x_f16.nvfp4_quantize_act().map_err(ferr)?;
            let gu = gu_t.gemv_indexed(&iota, &px, &sx, t > 1).map_err(ferr)?;
            let (ph, sh) = match self.cfg.activation {
                Activation::Silu => gu.silu_mul_quant_nvfp4(1.0).map_err(ferr)?,
                _ => {
                    let hh = self.swiglu(&gu)?;
                    let hh = if hh.dtype() == DType::F16 { hh } else { to_f16(&hh)? };
                    hh.nvfp4_quantize_act().map_err(ferr)?
                }
            };
            dn_t.gemv_indexed(&iota, &ph, &sh, true).map_err(ferr)?
        } else {
            let hh = match self.cfg.activation {
                Activation::Silu => match gu_t.gemv_indexed_dense_swiglu(&iota, &x_rows, t > 1) {
                    Ok(h) => h,
                    Err(_) => {
                        let gu = gu_t.gemv_indexed_dense(&iota, &x_rows, t > 1).map_err(ferr)?;
                        self.swiglu(&gu)?
                    }
                },
                Activation::Relu2Clamp(lim) => match gu_t.gemv_indexed_dense_relu2c(&iota, &x_rows, t > 1, lim as f32) {
                    Ok(h) => h,
                    Err(_) => {
                        let gu = gu_t.gemv_indexed_dense(&iota, &x_rows, t > 1).map_err(ferr)?;
                        self.swiglu(&gu)?
                    }
                },
                _ => {
                    let gu = gu_t.gemv_indexed_dense(&iota, &x_rows, t > 1).map_err(ferr)?;
                    self.swiglu(&gu)?
                }
            };
            let hh = if hh.is_contiguous() { hh } else { hh.contiguous().map_err(ferr)? };
            // down — строками по парам и детерминированная взвешенная сумма по
            // k слотам токена (атомарное накопление давало разный порядок сумм
            // от прогона к прогону — жадный выбор «плавал» на почти равных).
            dn_t.gemv_indexed_dense(&iota, &hh, true).map_err(ferr)?
        };
        drop(guard);
        let mixed = match rows.weighted_rows_sum_fused(&w, t, k) {
            Ok(m) => m,
            Err(_) => {
                let scale = w.reshape(vec![t * k, 1]).and_then(|s| s.to_dtype(rows.dtype())).map_err(ferr)?;
                rows.broadcast_mul(&scale)
                    .and_then(|r| r.reshape((t, k, h)))
                    .and_then(|r| r.sum([1usize]))
                    .and_then(|r| r.reshape((t, h)))
                    .map_err(ferr)?
            }
        };
        let mixed = self.to_compute(mixed)?;
        Ok(Some(match &self.shared {
            Some(shared) => {
                let s = self.shared_forward(shared, x)?;
                mixed.add(&s).map_err(ferr)?
            }
            None => mixed,
        }))
    }

    pub fn zc_decode_ready(&self) -> bool {
        let Ok(guard) = self.zc.layer.lock() else { return false };
        let Some(layer) = guard.as_ref() else { return false };
        if !layer.has_decode_scratch(self.cfg.num_experts_per_tok) {
            return false;
        }
        if self.cfg.ext.select_bias.is_some() && self.zc_select_bias.get().is_none() {
            return false;
        }
        true
    }

    pub fn zc_stage_async_start(&self, router_in: &Tensor) -> Result<Option<ZcAsyncHandle>, ModelError> {
        let (Some(pool), ExpertStore::Lazy { source, count }) = (&self.zc_pool, &self.experts) else {
            return Ok(None);
        };
        if !self.cfg.ext.sigmoid_scoring
            || self.cfg.per_expert_scale.is_some()
            || router_in.dims()[0] != 1
            || !matches!(router_in.dtype(), DType::F16 | DType::BF16)
            || !router_in.is_contiguous()
            || self.router.dtype() != DType::F32
            || !self.router.is_contiguous()
            || self.cfg.num_experts > 1024
            || self.cfg.num_experts_per_tok > 64
            || router_in.dims()[1] % 4 != 0
        {
            return Ok(None);
        }
        let mut guard = self.zc.layer.lock().map_err(|_| ModelError::Forward("zero-copy: состояние отравлено".into()))?;
        if guard.is_none() {
            if synaptix_core::device::cuda::graph_capturing() {
                return Err(ModelError::Forward("MoE zero-copy: сборка слоя под захватом CUDA-графа запрещена".into()));
            }
            if pool.slots_per_layer().min(*count) < pool.min_slots().min(*count) {
                return Ok(None);
            }
            let probe = source.fetch(self.layer_id, 0, Device::Cpu)?;
            let (Some(gq), Some(dq)) = (probe.0.quant_weight(), probe.1.quant_weight()) else { return Ok(None) };
            let dtype = gq.dtype();
            if !crate::moe_zc::zc_format(dtype) || dq.dtype() != dtype {
                return Ok(None);
            }
            let seed = self.zc.seed.lock().ok().map(|s| s.clone()).filter(|s| s.len() == *count);
            let built = crate::moe_zc::ZcLayer::build(
                source.as_ref(),
                self.layer_id,
                *count,
                dtype,
                (gq.n(), gq.k()),
                (dq.n(), dq.k()),
                pool,
                seed.as_deref(),
            )?;
            match built {
                Some(l) => self.zc.store_layer(&mut guard, l),
                None => return Ok(None),
            }
        }
        let layer = guard.as_ref().expect("собран выше");
        let ferr = |e: SynError| ModelError::Forward(format!("MoE zero-copy: {e}"));
        let bias_t: Option<Tensor> = match &self.cfg.ext.select_bias {
            Some(b) => Some(match self.zc_select_bias.get() {
                Some(t) => t.clone(),
                None => {
                    if synaptix_core::device::cuda::graph_capturing() {
                        return Err(ModelError::Forward("MoE zero-copy: кэш select_bias под захватом CUDA-графа запрещён".into()));
                    }
                    let t = Tensor::from_vec(b.clone(), vec![b.len()], self.device).map_err(ferr)?;
                    let _ = self.zc_select_bias.set(t.clone());
                    t
                }
            }),
            None => None,
        };
        let scale = if self.cfg.ext.routed_scale > 0.0 { self.cfg.ext.routed_scale } else { 1.0 };
        let scratch = layer.stage_routed_sigmoid_async(
            pool,
            self.cfg.num_experts_per_tok,
            &self.router,
            router_in,
            bias_t.as_ref(),
            scale,
        )?;
        Ok(Some(ZcAsyncHandle { scratch, _router_in: router_in.clone() }))
    }

    pub fn zc_finish_rows(&self, x: &Tensor, handle: ZcAsyncHandle) -> Result<(Tensor, Tensor), ModelError> {
        let ferr = |e: SynError| ModelError::Forward(format!("MoE zero-copy: {e}"));
        handle.scratch.sync.join_loader_to_default().map_err(ferr)?;
        let xa = if matches!(x.dtype(), DType::F16 | DType::BF16) { x.clone() } else { to_f16(x)? };
        let xa = if xa.is_contiguous() { xa } else { xa.contiguous().map_err(ferr)? };
        let sc = &handle.scratch;
        let rows = if !sc.gu_t.is_dense() && !sc.dn_t.is_dense() {
            let x_f16 = if xa.dtype() == DType::F16 { xa } else { to_f16(&xa)? };
            let (px, sx) = x_f16.nvfp4_quantize_act().map_err(ferr)?;
            let gu = sc.gu_t.gemv_indexed(&sc.iota, &px, &sx, false).map_err(ferr)?;
            let hh = self.swiglu(&gu)?;
            let hh = if hh.dtype() == DType::F16 { hh } else { to_f16(&hh)? };
            let (ph, sh) = hh.nvfp4_quantize_act().map_err(ferr)?;
            sc.dn_t.gemv_indexed(&sc.iota, &ph, &sh, true).map_err(ferr)?
        } else {
            let hh = match self.cfg.activation {
                Activation::Relu2Clamp(lim) => match sc.gu_t.gemv_indexed_dense_relu2c(&sc.iota, &xa, false, lim as f32) {
                    Ok(h) => h,
                    Err(_) => {
                        let gu = sc.gu_t.gemv_indexed_dense(&sc.iota, &xa, false).map_err(ferr)?;
                        self.swiglu(&gu)?
                    }
                },
                Activation::Silu => match sc.gu_t.gemv_indexed_dense_swiglu(&sc.iota, &xa, false) {
                    Ok(h) => h,
                    Err(_) => {
                        let gu = sc.gu_t.gemv_indexed_dense(&sc.iota, &xa, false).map_err(ferr)?;
                        self.swiglu(&gu)?
                    }
                },
                _ => {
                    let gu = sc.gu_t.gemv_indexed_dense(&sc.iota, &xa, false).map_err(ferr)?;
                    self.swiglu(&gu)?
                }
            };
            let hh = if hh.is_contiguous() { hh } else { hh.contiguous().map_err(ferr)? };
            sc.dn_t.gemv_indexed_dense(&sc.iota, &hh, true).map_err(ferr)?
        };
        let wts = sc.wts.clone();
        drop(handle);
        Ok((rows, wts))
    }

    /// Top-`k` экспертов, которых роутер ЭТОГО слоя выбрал бы для `x: [1, H]`
    /// — для предсказательной подкачки: вход берётся у предыдущего слоя.
    pub fn predict_topk(&self, x: &Tensor, k: usize) -> Result<Vec<u32>, ModelError> {
        let logits = x
            .to_dtype(DType::F32)
            .and_then(|xf| xf.linear(&self.router))
            .map_err(|err| ModelError::Forward(format!("предсказание MoE: {err}")))?;
        let (_, idx) = logits
            .topk_rows(k)
            .map_err(|err| ModelError::Forward(format!("предсказание MoE: top-k: {err}")))?;
        idx.to_device(Device::Cpu)
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<u32>())
            .map_err(|err| ModelError::Forward(format!("предсказание MoE: индексы: {err}")))
    }

    /// Асинхронно поднять на карту экспертов `ids` (предсказанных для этого
    /// слоя по входу предыдущего), которых нет в кэше: копии идут в
    /// loader-стриме и перекрываются со счётом в default. В кэш эксперты
    /// попадут в [`Self::adopt_prefetch`] — после того как default дождётся
    /// копий. `None` — подкачивать нечего или путь неприменим.
    pub fn prefetch_async(&self, ids: &[u32], max: usize) -> Option<AsyncPrefetch> {
        let cache = self.cache.as_ref()?;
        let ExpertStore::Lazy { source, count } = &self.experts else { return None };
        let Device::Cuda(ord) = self.device else { return None };
        let mut missing: Vec<u32> = Vec::with_capacity(ids.len());
        for &e in ids {
            if (e as usize) < *count && !missing.contains(&e) && !cache.contains((self.layer_id, e as usize)) {
                missing.push(e);
            }
            if missing.len() >= max {
                break;
            }
        }
        if missing.is_empty() {
            return None;
        }
        // Только с запасом VRAM: под нехваткой аллокатор зовёт вытеснение, а
        // память вытесненных (их читатели — в default) не должна достаться
        // копиям loader-стрима без ожидания.
        let need = missing.len() * self.expert_bytes().max(1);
        if free_vram_cached(ord) < need + (512usize << 20) {
            return None;
        }
        synaptix_core::device::cuda::loader_wait_default(ord).ok()?;
        let loader = synaptix_core::device::cuda::loader_stream(ord).ok()?;
        synaptix_core::device::cuda::set_alloc_stream(Some(loader));
        let mut experts = Vec::with_capacity(missing.len());
        {
            let _experts_pool = synaptix_core::device::cuda::ExpertsAllocGuard::for_device(self.device);
            let _staging = synaptix_core::device::cuda::PinnedStageGuard::new();
            for e in missing {
                let Ok((gate_up, down)) = source.fetch(self.layer_id, e as usize, self.device) else { continue };
                for w in [gate_up.quant_weight(), down.quant_weight()].into_iter().flatten() {
                    w.mark_expert_pool();
                }
                experts.push((e, Expert { gate_up, down }));
            }
        }
        synaptix_core::device::cuda::set_alloc_stream(None);
        let done = synaptix_core::device::cuda::LoaderDone::record(ord).ok()?;
        Some(AsyncPrefetch { layer: self.layer_id, experts, done })
    }

    /// Принять асинхронную подкачку этого слоя: default ждёт копий (на карте,
    /// без блокировки хоста), эксперты ложатся в кэш.
    pub fn adopt_prefetch(&self, p: AsyncPrefetch) {
        let Some(cache) = &self.cache else { return };
        if p.layer != self.layer_id || p.done.wait_default().is_err() {
            return;
        }
        let n = p.experts.len() as u64;
        for (e, ex) in p.experts {
            cache.insert((self.layer_id, e as usize), Arc::new(ex));
        }
        cache.note_prefetched(n);
    }

    /// Номер слоя в общем кэше экспертов.    /// Номер слоя в общем кэше экспертов.
    pub fn layer_id(&self) -> usize {
        self.layer_id
    }

    /// Есть ли эксперт слоя на устройстве (без учёта попадания в статистике).
    pub fn resident(&self, expert: usize) -> bool {
        self.cache.as_ref().is_some_and(|c| c.contains((self.layer_id, expert)))
    }

    /// Персональный множитель эксперта (Gemma-4) поверх нормированных весов
    /// top-k. Без него — no-op.
    fn scale_per_expert(&self, experts: &[u32], weights: &mut [f32]) {
        let Some(scale) = self.cfg.per_expert_scale.as_deref() else { return };
        for (w, e) in weights.iter_mut().zip(experts) {
            *w *= scale.get(*e as usize).copied().unwrap_or(1.0);
        }
    }

    /// `x: [T, H]` → `[T, H]`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor, ModelError> {
        self.forward_routed(x, None)
    }

    /// То же, но роутер смотрит на СВОЙ вход `router_in: [T, H]`, а не на тот,
    /// что уходит экспертам. У Gemma-4 это разные тензоры: эксперты получают
    /// `pre_feedforward_layernorm_2(x)`, роутер — ту же норму без веса,
    /// домноженную на `router.scale·H^-1/2` (свёрнуто в вес нормы вызывающим).
    pub fn forward_routed(
        &self,
        x: &Tensor,
        router_in: Option<&Tensor>,
    ) -> Result<Tensor, ModelError> {
        if x.rank() != 2 || x.dims()[1] != self.cfg.hidden_size {
            return Err(ModelError::Forward(format!(
                "MoE: вход {:?}, ожидался [T, {}]",
                x.dims(),
                self.cfg.hidden_size
            )));
        }
        if let Some(r) = router_in {
            let want = [x.dims()[0], self.cfg.ext.router_hidden.unwrap_or(self.cfg.hidden_size)];
            if r.dims() != want {
                return Err(ModelError::Forward(format!(
                    "MoE: вход роутера {:?} не совпал с входом экспертов {:?}",
                    r.dims(),
                    x.dims()
                )));
            }
        }
        let total = x.dims()[0];
        let mut parts: Vec<Tensor> = Vec::new();
        for start in (0..total).step_by(self.cfg.chunk.max(1)) {
            let len = self.cfg.chunk.max(1).min(total - start);
            let chunk = x
                .narrow(0, start, len)
                .and_then(|t| t.contiguous())
                .map_err(|e| ModelError::Forward(format!("MoE: срез токенов: {e}")))?;
            let rchunk = match router_in {
                Some(r) => Some(
                    r.narrow(0, start, len)
                        .and_then(|t| t.contiguous())
                        .map_err(|e| ModelError::Forward(format!("MoE: срез роутера: {e}")))?,
                ),
                None => None,
            };
            let out = match self.forward_chunk(&chunk, rchunk.as_ref()) {
                Ok(out) => out,
                Err(e) if is_oom(&e) => {
                    // Кэш экспертов держит память, которой не хватило активациям:
                    // отдаём половину ЗАНЯТОГО (не ёмкости — она константа, и
                    // делить её пополам на полупустом кэше значит не отдать
                    // ничего) и опускаем ёмкость, иначе кэш наберёт обратно
                    // ровно те же гигабайты ещё до конца чанка.
                    let Some(cache) = &self.cache else { return Err(e) };
                    let want = (cache.used_bytes() / 2).max(MIN_CACHE_BYTES);
                    cache.set_capacity(want);
                    self.forward_chunk(&chunk, rchunk.as_ref())?
                }
                Err(e) => return Err(e),
            };
            parts.push(out);
        }
        let out = if parts.len() == 1 {
            parts.pop().expect("одна часть")
        } else {
            let refs: Vec<&Tensor> = parts.iter().collect();
            Tensor::cat(&refs, 0).map_err(|e| ModelError::Forward(format!("MoE: сборка: {e}")))?
        };
        Ok(out)
    }

    fn forward_chunk(&self, x: &Tensor, router_in: Option<&Tensor>) -> Result<Tensor, ModelError> {
        use crate::profile::stage;
        if synaptix_core::quant::calib::active() {
            return self.forward_chunk_calib(x, router_in);
        }
        let t = x.dims()[0];
        let k = self.cfg.num_experts_per_tok;
        let routed = router_in.unwrap_or(x);
        let zc_rows = zc_decode_rows();
        if t <= zc_rows {
            if let Some(out) = stage("moe:zc", || self.forward_zc(x, router_in))? {
                if std::env::var("SYN_ZC_SYNC").as_deref() == Ok("1") {
                    if let Device::Cuda(o) = self.device {
                        let _ = synaptix_core::device::cuda::synchronize_all(o);
                    }
                }
                if zc_check() {
                    // Сверка с прежним путём (отладка): тот же вход, батч GEMV.
                    let (experts, weights) = self.route(routed)?;
                    self.prefetch(&experts, &weights, true);
                    if let Some(want) = self.forward_pairs_batched(x, &experts, &weights)? {
                        let d = out.to_dtype(DType::F32).and_then(|a| want.to_dtype(DType::F32).and_then(|b| a.sub(&b)))
                            .and_then(|d| d.sqr()).and_then(|d| d.sum_all()).and_then(|v| v.to_device(Device::Cpu)).and_then(|v| v.flatten_all()).and_then(|v| v.to_vec1::<f32>()).map(|v| v[0]).unwrap_or(f32::NAN);
                        let n = want.to_dtype(DType::F32).and_then(|b| b.sqr()).and_then(|d| d.sum_all()).and_then(|v| v.to_device(Device::Cpu)).and_then(|v| v.flatten_all()).and_then(|v| v.to_vec1::<f32>()).map(|v| v[0]).unwrap_or(f32::NAN);
                        let rel = (d / n.max(1e-30)).sqrt();
                        if !(rel < 2e-2) {
                            eprintln!("[zc-check] слой {} t={t}: отн. расхождение {rel:.3e}", self.layer_id);
                        }
                    }
                }
                return Ok(out);
            }
        }
        if synaptix_core::device::cuda::graph_capturing() {
            return Err(ModelError::Forward("MoE: хостовый роутинг под захватом CUDA-графа запрещён".into()));
        }
        let (experts, weights) = stage("moe:route", || self.route(routed))?;
        if self.zc_pool.is_some() && t > zc_rows {
            if let Ok(mut seed) = self.zc.seed.lock() {
                if seed.len() != self.cfg.num_experts {
                    *seed = vec![0.0; self.cfg.num_experts];
                }
                for e in &experts {
                    seed[*e as usize] += 1.0;
                }
            }
        }
        if t == 1 {
            route_trace::record(self.layer_id, &experts);
            LAST_ROUTE.with(|c| *c.borrow_mut() = experts.clone());
        }
        if t > zc_rows {
            if let Some(out) = stage("moe:zc_prefill", || self.forward_zc_prefill(x, &experts, &weights))? {
                return Ok(out);
            }
        }

        // Промахи поднимаются одной параллельной пачкой до счёта: батчевый
        // путь берёт экспертов из кэша по одному, и очередь в один поток к
        // страницам бандла стоит дороже самого умножения. Для сегментного
        // группового GEMM (префилл NVFP4) пропускаем общий prefetch на все 512
        // экспертов: группы по `SYN_MOE_GROUP` подкачиваются конвейером в фоне
        // параллельно с вычислением текущей группы на GPU.
        let batchable = t <= batch_tokens();
        if batchable {
            stage("moe:prefetch", || self.prefetch(&experts, &weights, true));
            if let Some(out) = self.forward_pairs_batched(x, &experts, &weights)? {
                return Ok(out);
            }
        } else {
            if let Some(out) = self.forward_chunk_segmented(x, &experts, &weights)? {
                return Ok(out);
            }
            if let Some(out) = self.forward_chunk_cached_grouped_dense(x, &experts, &weights)? {
                return Ok(out);
            }
            stage("moe:prefetch", || self.prefetch(&experts, &weights, false));
        }
        if let Some(out) = self.forward_chunk_grouped_dense(x, &experts, &weights)? {
            return Ok(out);
        }

        // Пары (токен, слот), сгруппированные по эксперту: каждый эксперт
        // получает один GEMM вместо GEMV на токен.
        let mut order: Vec<u32> = (0..(t * k) as u32).collect();
        order.sort_unstable_by_key(|p| (experts[*p as usize], *p));

        let gathered = stage("moe:gather", || -> Result<Tensor, ModelError> {
            let rows: Vec<u32> = order.iter().map(|p| *p / k as u32).collect();
            let row_idx = Tensor::from_vec::<_, u32>(rows, vec![t * k], self.device)
                .map_err(|e| ModelError::Forward(format!("MoE: индексы строк: {e}")))?;
            take_rows(x, &row_idx)
        })?;

        let mut outs: Vec<Tensor> = Vec::new();
        let mut pos = 0usize;
        let mut skipped = 0u64;
        while pos < order.len() {
            let expert = experts[order[pos] as usize];
            let mut end = pos + 1;
            while end < order.len() && experts[order[end] as usize] == expert {
                end += 1;
            }
            // Аварийный клапан: эксперт, которого нет на устройстве, а все его
            // пары в этом чанке весят меньше порога, не стоит переноса.
            if self.skip_expert(expert as usize, &order[pos..end], &weights) {
                skipped += (end - pos) as u64;
                outs.push(
                    Tensor::zeros(vec![end - pos, self.cfg.hidden_size], self.compute, self.device)
                        .map_err(|e| ModelError::Forward(format!("MoE: пропуск эксперта: {e}")))?,
                );
                pos = end;
                continue;
            }
            let slice = stage("moe:slice", || {
                gathered
                    .narrow(0, pos, end - pos)
                    .and_then(|t| t.contiguous())
                    .map_err(|e| ModelError::Forward(format!("MoE: срез эксперта {expert}: {e}")))
            })?;
            let out = stage("moe:expert", || self.expert_forward(expert as usize, &slice))?;
            let out = if out.dtype() == self.compute {
                out
            } else {
                self.to_compute(out)?
            };
            outs.push(out);
            pos = end;
        }
        if skipped > 0 {
            if let Some(cache) = &self.cache {
                cache.note_skipped(skipped);
            }
        }

        let stacked = stage("moe:stack", || -> Result<Tensor, ModelError> {
            let refs: Vec<&Tensor> = outs.iter().collect();
            if refs.len() == 1 {
                return Ok(outs[0].clone());
            }
            Tensor::cat(&refs, 0)
                .map_err(|e| ModelError::Forward(format!("MoE: сборка экспертов: {e}")))
        })?;

        self.mix_back(stacked, &order, &weights, t, x)
    }

    /// Проход под калибровку квантования: простой путь «эксперт за экспертом»
    /// с записью вторых моментов входа каждой матрицы — `…gate_up_proj#e`
    /// (строки, которые роутер отдал эксперту) и `…down_proj#e` (его
    /// промежуточный вектор). Скорость не важна: это разовый прогон.
    fn forward_chunk_calib(&self, x: &Tensor, router_in: Option<&Tensor>) -> Result<Tensor, ModelError> {
        use synaptix_core::quant::calib;
        let t = x.dims()[0];
        let k = self.cfg.num_experts_per_tok;
        let ferr = |e: SynError| ModelError::Forward(format!("MoE калибровка: {e}"));
        let (experts, weights) = self.route(router_in.unwrap_or(x))?;
        self.prefetch(&experts, &weights, false);
        // Связи между входами слоя — общие на всех экспертов (вход у них один).
        calib::record_gram(&format!("{}.experts.gate_up_proj", self.prefix), x).map_err(ferr)?;
        let mut order: Vec<u32> = (0..(t * k) as u32).collect();
        order.sort_unstable_by_key(|p| (experts[*p as usize], *p));
        let rows: Vec<u32> = order.iter().map(|p| *p / k as u32).collect();
        let row_idx = Tensor::from_vec::<_, u32>(rows, vec![t * k], self.device).map_err(ferr)?;
        let gathered = take_rows(x, &row_idx)?;
        let mut outs: Vec<Tensor> = Vec::new();
        let mut pos = 0usize;
        while pos < order.len() {
            let expert = experts[order[pos] as usize] as usize;
            let mut end = pos + 1;
            while end < order.len() && experts[order[end] as usize] as usize == expert {
                end += 1;
            }
            let slice = gathered.narrow(0, pos, end - pos).and_then(|t| t.contiguous()).map_err(ferr)?;
            calib::record(&format!("{}.experts.gate_up_proj#{expert}", self.prefix), &slice).map_err(ferr)?;
            let run = |gate_up: &QLinear, down: &QLinear| -> Result<Tensor, ModelError> {
                let h = self.swiglu(&gate_up.forward(&slice)?)?;
                calib::record(&format!("{}.experts.down_proj#{expert}", self.prefix), &h).map_err(ferr)?;
                down.forward(&h)
            };
            let out = match (&self.experts, &self.cache) {
                (ExpertStore::Resident(all), None) => {
                    let e = all.get(expert).ok_or_else(|| ModelError::Forward(format!("MoE: нет эксперта {expert}")))?;
                    run(&e.gate_up, &e.down)?
                }
                (_, Some(cache)) => {
                    let e = self.resident_expert(expert, cache)?;
                    run(&e.gate_up, &e.down)?
                }
                _ => return Err(ModelError::Forward("MoE калибровка: ленивые эксперты без кэша".into())),
            };
            outs.push(if out.dtype() == self.compute { out } else { self.to_compute(out)? });
            pos = end;
        }
        let refs: Vec<&Tensor> = outs.iter().collect();
        let stacked = if refs.len() == 1 { outs[0].clone() } else { Tensor::cat(&refs, 0).map_err(ferr)? };
        self.mix_back(stacked, &order, &weights, t, x)
    }

    /// Хвост префилла MoE: вес роутера на пару, строки на места, сумма по
    /// k слотам, shared-эксперт. `stacked[j]` — выход пары `order[j]`.
    fn mix_back(
        &self,
        stacked: Tensor,
        order: &[u32],
        weights: &[f32],
        t: usize,
        x: &Tensor,
    ) -> Result<Tensor, ModelError> {
        use crate::profile::stage;
        let k = self.cfg.num_experts_per_tok;
        // Вес пары применяется до возврата строк на места.
        let scale: Vec<f32> = order.iter().map(|p| weights[*p as usize]).collect();
        let scale = Tensor::from_vec::<_, f32>(scale, vec![t * k, 1], self.device)
            .and_then(|s| s.to_dtype(stacked.dtype()))
            .map_err(|e| ModelError::Forward(format!("MoE: веса роутера: {e}")))?;
        let scaled = stacked
            .broadcast_mul(&scale)
            .map_err(|e| ModelError::Forward(format!("MoE: взвешивание: {e}")))?;

        // Обратная перестановка: строка, посчитанная на позиции `j`,
        // принадлежит паре `order[j]`.
        let mut inverse = vec![0u32; order.len()];
        for (j, p) in order.iter().enumerate() {
            inverse[*p as usize] = j as u32;
        }
        let inverse = Tensor::from_vec::<_, u32>(inverse, vec![t * k], self.device)
            .map_err(|e| ModelError::Forward(format!("MoE: обратные индексы: {e}")))?;
        let mixed = stage("moe:scatter", || -> Result<Tensor, ModelError> {
            let restored = take_rows(&scaled, &inverse)?;
            restored
                .reshape((t, k, self.cfg.hidden_size))
                .and_then(|m| m.sum([1usize]))
                .map_err(|e| ModelError::Forward(format!("MoE: сумма по экспертам: {e}")))
        })?;
        let mixed = self.to_compute(mixed)?;

        match &self.shared {
            Some(shared) => {
                let s = stage("moe:shared", || self.shared_forward(shared, x))?;
                mixed
                    .add(&s)
                    .map_err(|e| ModelError::Forward(format!("MoE: shared expert: {e}")))
            }
            None => Ok(mixed),
        }
    }

    /// Префилл по портируемой таблице экспертов (карты без FP4 MMA, любой
    /// квант-формат): строки пар сортируются по эксперту, gate_up и down —
    /// по одному групповому GEMM на слой с деквантом веса в smem. Прежний
    /// путь — цикл по экспертам, у каждого деквант в глобальную память и свой
    /// GEMM. `None` — таблицы нет или она NVFP4.
    fn forward_chunk_grouped_dense(
        &self,
        x: &Tensor,
        experts: &[u32],
        weights: &[f32],
    ) -> Result<Option<Tensor>, ModelError> {
        use crate::profile::stage;
        let Some((gate_up, down)) = &self.dev_tables else { return Ok(None) };
        if !gate_up.is_dense()
            || !down.is_dense()
            || gate_up.is_plain()
            || down.is_plain()
            || self.cfg.skip_below > 0.0
            || !matches!(x.dtype(), DType::F16 | DType::BF16)
            || moe_grouped_dense_off()
        {
            return Ok(None);
        }
        let t = x.dims()[0];
        let k = self.cfg.num_experts_per_tok;
        let ferr = |e: SynError| ModelError::Forward(format!("MoE групповой GEMM: {e}"));
        let mut order: Vec<u32> = (0..(t * k) as u32).collect();
        order.sort_unstable_by_key(|p| (experts[*p as usize], *p));
        let mut segments: Vec<(u32, u32, u32)> = Vec::new();
        let mut pos = 0usize;
        while pos < order.len() {
            let e = experts[order[pos] as usize];
            let mut end = pos + 1;
            while end < order.len() && experts[order[end] as usize] == e {
                end += 1;
            }
            segments.push((e, pos as u32, end as u32));
            pos = end;
        }
        // Строки токенов собираются самим ядром по индексам — без копии
        // активации на каждую пару.
        let rows: Vec<u32> = order.iter().map(|p| *p / k as u32).collect();
        let row_idx = Tensor::from_vec::<_, u32>(rows, vec![t * k], self.device)
            .map_err(|e| ModelError::Forward(format!("MoE: индексы строк: {e}")))?;
        let xc = if x.is_contiguous() { x.clone() } else { x.contiguous().map_err(ferr)? };
        // FP8 MMA (sm_89+): активация в MXFP8, как у нативного пути Blackwell.
        let fp8 = !moe_fp8_off();
        let gu = stage("moe:gg_gate_up", || gate_up.gemm_grouped_dense_rows(&xc, Some(&row_idx), &segments, fp8))
            .map_err(ferr)?;
        let h = self.swiglu(&gu)?;
        let h = if h.is_contiguous() { h } else { h.contiguous().map_err(ferr)? };
        let parts = stage("moe:gg_down", || down.gemm_grouped_dense_rows(&h, None, &segments, fp8)).map_err(ferr)?;
        let parts = if parts.dtype() == self.compute { parts } else { self.to_compute(parts)? };
        self.mix_back(parts, &order, weights, t, x).map(Some)
    }

    /// Префилл по кэшу оффлоада для всех блочно-квантованных форматов (IQ3_S-128,
    /// Q4_K, MXFP8 и т.д.): двойная буферизация подкачки из RAM по группам
    /// `segmented_group()` + по одному FP8/FP16 групповому GEMM (`gemm_grouped_dense_rows`)
    /// с деквантом в smem вместо 512 отдельных деквантов в глобальную память и 512 GEMM.
    fn forward_chunk_cached_grouped_dense(
        &self,
        x: &Tensor,
        experts: &[u32],
        weights: &[f32],
    ) -> Result<Option<Tensor>, ModelError> {
        use crate::profile::stage;
        let Some(cache) = &self.cache else { return Ok(None) };
        if !self.device.is_cuda()
            || !matches!(x.dtype(), DType::F16 | DType::BF16)
            || self.cfg.skip_below > 0.0
            || moe_grouped_dense_off()
        {
            return Ok(None);
        }
        let t = x.dims()[0];
        let k = self.cfg.num_experts_per_tok;
        let ferr = |e: SynError| ModelError::Forward(format!("MoE групповой GEMM (кэш): {e}"));
        let mut order: Vec<u32> = (0..(t * k) as u32).collect();
        order.sort_unstable_by_key(|p| (experts[*p as usize], *p));
        let mut raw_groups: Vec<(usize, usize, usize)> = Vec::new();
        let mut pos = 0usize;
        while pos < order.len() {
            let e = experts[order[pos] as usize] as usize;
            let mut end = pos + 1;
            while end < order.len() && experts[order[end] as usize] as usize == e {
                end += 1;
            }
            raw_groups.push((e, pos, end));
            pos = end;
        }
        if raw_groups.is_empty() {
            return Ok(None);
        }
        // Резидентные в кэше эксперты идут первыми: GPU сразу считает первую
        // группу, пока фоновый поток подкачивает следующую из RAM.
        raw_groups.sort_unstable_by_key(|&(e, _, _)| (!cache.contains((self.layer_id, e)), e));

        // Перекладываем `order` и `rows` в порядке `raw_groups`.
        let mut order_sorted: Vec<u32> = Vec::with_capacity(t * k);
        let mut rows_sorted: Vec<u32> = Vec::with_capacity(t * k);
        let mut segs: Vec<(usize, usize, usize)> = Vec::with_capacity(raw_groups.len());
        for &(e, p0, p1) in &raw_groups {
            let s0 = order_sorted.len();
            for &p in &order[p0..p1] {
                order_sorted.push(p);
                rows_sorted.push(p / k as u32);
            }
            segs.push((e, s0, order_sorted.len()));
        }

        let xc = if x.is_contiguous() { x.clone() } else { x.contiguous().map_err(ferr)? };
        let fp8 = !moe_fp8_off();
        let group_n = segmented_group();
        let mut parts: Vec<Tensor> = Vec::new();
        let mut unsupported = false;

        std::thread::scope(|scope| -> Result<(), ModelError> {
            let mut g0 = 0usize;
            let mut bg_fetch: Option<std::thread::ScopedJoinHandle<'_, ()>> = None;
            if !segs.is_empty() {
                let g1 = group_n.min(segs.len());
                let ids: Vec<u32> = segs[0..g1].iter().map(|(e, _, _)| *e as u32).collect();
                if let Some(job) = self.fetch_job(&ids, &vec![1.0; ids.len()], false) {
                    stage("moe:prefetch", || job.run());
                }
            }
            while g0 < segs.len() {
                let g1 = (g0 + group_n).min(segs.len());
                if let Some(h) = bg_fetch.take() {
                    let _ = h.join();
                }
                let ids: Vec<u32> = segs[g0..g1].iter().map(|(e, _, _)| *e as u32).collect();
                if let Some(job) = self.fetch_job(&ids, &vec![1.0; ids.len()], false) {
                    stage("moe:prefetch", || job.run());
                }
                let mut held: Vec<Arc<Expert>> = Vec::with_capacity(g1 - g0);
                for (e, _, _) in &segs[g0..g1] {
                    held.push(self.resident_expert(*e, cache)?);
                }
                let gu_q: Option<Vec<&QuantWeight>> = held.iter().map(|ex| ex.gate_up.quant_weight()).collect();
                let dn_q: Option<Vec<&QuantWeight>> = held.iter().map(|ex| ex.down.quant_weight()).collect();
                let tables = match (gu_q, dn_q) {
                    (Some(gq), Some(dq)) => {
                        match (ExpertTable::build_dense(&gq), ExpertTable::build_dense(&dq)) {
                            (Some(gt), Some(dt)) => Some((gt, dt)),
                            _ => None,
                        }
                    }
                    _ => None,
                };
                let Some((gu_t, dn_t)) = tables else {
                    if g0 == 0 {
                        unsupported = true;
                        break;
                    }
                    return Err(ModelError::Forward("MoE групповой GEMM (кэш): неоднородный формат экспертов в слое".into()));
                };
                // Фоновая подкачка следующей группы, пока GPU считает текущую.
                if g1 < segs.len() {
                    let g2 = (g1 + group_n).min(segs.len());
                    let next_ids: Vec<u32> = segs[g1..g2].iter().map(|(e, _, _)| *e as u32).collect();
                    if let Some(job) = self.fetch_job(&next_ids, &vec![1.0; next_ids.len()], false) {
                        bg_fetch = Some(scope.spawn(move || job.run()));
                    }
                }
                let (r0, r1) = (segs[g0].1, segs[g1 - 1].2);
                let segments: Vec<(u32, u32, u32)> = segs[g0..g1]
                    .iter()
                    .enumerate()
                    .map(|(u, &(_, s0, s1))| (u as u32, (s0 - r0) as u32, (s1 - r0) as u32))
                    .collect();
                let row_idx = Tensor::from_vec::<_, u32>(rows_sorted[r0..r1].to_vec(), vec![r1 - r0], self.device)
                    .map_err(ferr)?;
                let gu = stage("moe:gg_gate_up", || gu_t.gemm_grouped_dense_rows(&xc, Some(&row_idx), &segments, fp8))
                    .map_err(ferr)?;
                let h = self.swiglu(&gu)?;
                let h = if h.is_contiguous() { h } else { h.contiguous().map_err(ferr)? };
                let out_g = stage("moe:gg_down", || dn_t.gemm_grouped_dense_rows(&h, None, &segments, fp8))
                    .map_err(ferr)?;
                parts.push(out_g);
                g0 = g1;
            }
            if let Some(h) = bg_fetch.take() {
                let _ = h.join();
            }
            Ok(())
        })?;

        if unsupported {
            return Ok(None);
        }
        let stacked = if parts.len() == 1 {
            parts.pop().expect("одна группа")
        } else {
            let refs: Vec<&Tensor> = parts.iter().collect();
            Tensor::cat(&refs, 0).map_err(ferr)?
        };
        let stacked = if stacked.dtype() == self.compute { stacked } else { self.to_compute(stacked)? };
        self.mix_back(stacked, &order_sorted, weights, t, x).map(Some)
    }

    /// Префилл по резидентным NVFP4-экспертам без оффлоада: строки каждого
    /// эксперта кладутся в сегмент, выровненный на 128 (тайл масштабов
    /// NVFP4 и блок группового GEMM), и весь слой считается пятью ядрами:
    /// сбор строк, квант буфера, групповой GEMM gate_up, слитая
    /// `act(gate)·up` + квант, групповой GEMM down. Прежний цикл делал ~13
    /// ядер НА ЭКСПЕРТА (срез, обнуление хвоста, квант, GEMM, два среза
    /// gate/up, активация, умножение, обнуление, квант, GEMM, каст) по
    /// 22 блока на запуск — 11 мс на слой при 2048 токенах у Gemma-4.
    /// `None` — предпосылки не выполнены, считать прежним путём.
    fn forward_chunk_segmented(
        &self,
        x: &Tensor,
        experts: &[u32],
        weights: &[f32],
    ) -> Result<Option<Tensor>, ModelError> {
        use crate::profile::stage;
        // Эксперты либо резидентны целиком, либо приходят из кэша оффлоада:
        // к этому моменту `prefetch` поднял всех экспертов чанка, и группа
        // берётся по `Arc` — вытеснение из кэша посреди GEMM ей не страшно.
        let resident_all = match (&self.experts, &self.cache) {
            (ExpertStore::Resident(all), None) => Some(all),
            (ExpertStore::Lazy { .. }, Some(_)) | (ExpertStore::Resident(_), Some(_)) => None,
            (ExpertStore::Lazy { .. }, None) => return Ok(None),
        };
        if !self.device.is_cuda()
            || !matches!(x.dtype(), DType::BF16 | DType::F16)
            || self.cfg.hidden_size % 128 != 0
            || (if self.cfg.activation.gated() { 2 } else { 1 } * self.cfg.moe_intermediate_size) % 128 != 0
            || self.cfg.moe_intermediate_size % 64 != 0
            || self.cfg.skip_below > 0.0
        {
            return Ok(None);
        }
        let nvfp4_pair = |e: &Expert| {
            e.gate_up.quant_dtype() == Some(DType::NVFP4)
                && e.down.quant_dtype() == Some(DType::NVFP4)
        };
        if let Some(all) = resident_all {
            if !all.iter().all(nvfp4_pair) {
                return Ok(None);
            }
        }
        if moe_segmented_off() {
            return Ok(None);
        }
        // Групповой GEMM и пред-квантованные активации — только на FP4 MMA;
        // без него (карта ниже Blackwell) префилл идёт по экспертам обычным
        // `forward` → портируемый `linear_quant`.
        let nvfp4_native = synaptix_core::backend::registry::backend_for(self.device)
            .map(|b| b.quant_native(DType::NVFP4, self.device))
            .unwrap_or(false);
        if !nvfp4_native {
            return Ok(None);
        }

        let t = x.dims()[0];
        let k = self.cfg.num_experts_per_tok;
        let h = self.cfg.hidden_size;
        let mut order: Vec<u32> = (0..(t * k) as u32).collect();
        order.sort_unstable_by_key(|p| (experts[*p as usize], *p));

        // Раскладка сегментов: строки эксперта подряд, хвост до кратного 128
        // (256 у горячих ≥ 1280 строк — так GEMM не строит padded-копию)
        // дублирует первую строку сегмента с нулевым весом.
        let mut raw_groups: Vec<(usize, usize, usize)> = Vec::new();
        {
            let mut pos = 0usize;
            while pos < order.len() {
                let expert = experts[order[pos] as usize] as usize;
                let mut end = pos + 1;
                while end < order.len() && experts[order[end] as usize] as usize == expert {
                    end += 1;
                }
                raw_groups.push((expert, pos, end));
                pos = end;
            }
        }
        // Резидентные эксперты ставим в начало: первая группа сразу идёт в GEMM
        // на GPU без синхронного ожидания PCIe, пока фоновый поток подкачивает промахи.
        if resident_all.is_none() {
            if let Some(cache) = &self.cache {
                raw_groups.sort_unstable_by_key(|&(expert, _, _)| (!cache.contains((self.layer_id, expert)), expert));
            }
        }

        let mut rows: Vec<u32> = Vec::with_capacity(t * k + 128 * self.cfg.num_experts);
        let mut inverse = vec![0u32; t * k];
        let mut segs: Vec<(usize, usize, usize)> = Vec::new();
        for &(expert, pos, end) in &raw_groups {
            let cnt = end - pos;
            let m_pad = cnt.div_ceil(128) * 128;
            let start = rows.len();
            for (i, p) in order[pos..end].iter().enumerate() {
                rows.push(*p / k as u32);
                inverse[*p as usize] = (start + i) as u32;
            }
            // Хвост сегмента дублирует первую строку: в сборку он не попадает.
            let first = rows[start];
            rows.resize(start + m_pad, first);
            segs.push((expert, start, m_pad));
        }
        let r_pad = rows.len();

        let gathered = stage("moe:gather", || -> Result<Tensor, ModelError> {
            let row_idx = Tensor::from_vec::<_, u32>(rows, vec![r_pad], self.device)
                .map_err(|e| ModelError::Forward(format!("MoE: индексы строк: {e}")))?;
            take_rows(x, &row_idx)
        })?;

        // Весь буфер квантуется одним ядром: тайл масштабов NVFP4 — 128 строк,
        // и сегменты, выровненные на 128, читаются групповым GEMM по смещению.
        // С кэшем оффлоада эксперты берутся группами по `SYN_MOE_GROUP` штук:
        // `Arc` держит их живыми на время GEMM, и лишняя резидентность сверх
        // потолка кэша ограничена размером группы.
        let group_n = match resident_all {
            Some(_) => segs.len().max(1),
            None => segmented_group(),
        };
        let stacked = stage("moe:expert", || -> Result<Tensor, ModelError> {
            let mut parts: Vec<Tensor> = Vec::new();
            std::thread::scope(|scope| -> Result<(), ModelError> {
                let mut g0 = 0usize;
                let mut bg_fetch: Option<std::thread::ScopedJoinHandle<'_, ()>> = None;
                // Запускаем подкачку первой группы, если эксперты в оффлоаде.
                if resident_all.is_none() && self.cache.is_some() && !segs.is_empty() {
                    let g1 = group_n.min(segs.len());
                    let ids: Vec<u32> = segs[0..g1].iter().map(|(e, _, _)| *e as u32).collect();
                    if let Some(job) = self.fetch_job(&ids, &vec![1.0; ids.len()], false) {
                        stage("moe:prefetch", || job.run());
                    }
                }
                while g0 < segs.len() {
                    let g1 = (g0 + group_n).min(segs.len());
                    if let Some(h) = bg_fetch.take() {
                        let _ = h.join();
                    }
                    let row0 = segs[g0].1;
                    let row1 = segs[g1 - 1].1 + segs[g1 - 1].2;
                    let g_rows = row1 - row0;
                    let mut held: Vec<Arc<Expert>> = Vec::new();
                    let mut refs: Vec<&Expert> = Vec::with_capacity(g1 - g0);
                    match (resident_all, &self.cache) {
                        (Some(all), _) => {
                            for (e, _, _) in &segs[g0..g1] {
                                refs.push(&all[*e]);
                            }
                        }
                        (None, Some(cache)) => {
                            // Если кэш ужался во время фоновой подкачки — добираем недостающее.
                            let ids: Vec<u32> = segs[g0..g1].iter().map(|(e, _, _)| *e as u32).collect();
                            if let Some(job) = self.fetch_job(&ids, &vec![1.0; ids.len()], false) {
                                stage("moe:prefetch", || job.run());
                            }
                            for (e, _, _) in &segs[g0..g1] {
                                held.push(self.resident_expert(*e, cache)?);
                            }
                            for e in &held {
                                if !nvfp4_pair(e) {
                                    return Err(ModelError::Forward(NOT_NVFP4_EXPERT.into()));
                                }
                                refs.push(e.as_ref());
                            }
                            // Конвейер: пока GPU считает GEMM текущей группы,
                            // фоновый поток подкачивает следующую группу экспертов.
                            if g1 < segs.len() {
                                let next_g1 = (g1 + group_n).min(segs.len());
                                let next_ids: Vec<u32> =
                                    segs[g1..next_g1].iter().map(|(e, _, _)| *e as u32).collect();
                                if let Some(job) =
                                    self.fetch_job(&next_ids, &vec![1.0; next_ids.len()], false)
                                {
                                    bg_fetch = Some(scope.spawn(move || job.run()));
                                }
                            }
                        }
                        (None, None) => unreachable!("проверено выше"),
                    }
                    let mut gate_up: Vec<&QuantWeight> = Vec::with_capacity(refs.len());
                    let mut down: Vec<&QuantWeight> = Vec::with_capacity(refs.len());
                    for e in &refs {
                        let (gu, dn) = (
                            e.gate_up.quant_weight().expect("проверено выше"),
                            e.down.quant_weight().expect("проверено выше"),
                        );
                        // Групповому GEMM нужна перемешанная копия; из зеркала
                        // эксперт приходит уже перемешанным, иначе строим один раз.
                        gu.ensure_shuffled()
                            .and_then(|_| dn.ensure_shuffled())
                            .map_err(|e| ModelError::Forward(format!("MoE: перепаковка: {e}")))?;
                        gate_up.push(gu);
                        down.push(dn);
                    }
                    let row_off: Vec<u32> = segs[g0..g1].iter().map(|(_, s, _)| (*s - row0) as u32).collect();
                    let seg_rows: Vec<u32> = segs[g0..g1].iter().map(|(_, _, m)| *m as u32).collect();
                    let xin = if g0 == 0 && g1 == segs.len() {
                        gathered.clone()
                    } else {
                        gathered
                            .narrow(0, row0, g_rows)
                            .and_then(|t| t.contiguous())
                            .map_err(|e| ModelError::Forward(format!("MoE: срез группы: {e}")))?
                    };
                    let (px, sx) = xin
                        .nvfp4_quantize_act()
                        .map_err(|e| ModelError::Forward(format!("MoE: квант входа: {e}")))?;
                    let gu = QuantWeight::gemm_grouped(&gate_up, &px, &sx, &row_off, &seg_rows, g_rows, self.compute)
                        .map_err(|e| ModelError::Forward(format!("MoE: групповой GEMM gate_up: {e}")))?;
                    let (ph, sh) = match self.cfg.activation {
                        Activation::GeluTanh => gu.gelu_tanh_mul_quant_nvfp4(1.0),
                        Activation::Silu => gu.silu_mul_quant_nvfp4(1.0),
                        Activation::SwigluOai | Activation::SiluClamp(_) | Activation::Relu2Clamp(_) => self.swiglu(&gu).and_then(|h| if h.dtype() == DType::F16 { Ok(h) } else { to_f16(&h) })?.nvfp4_quantize_act(),
                    }
                    .map_err(|e| ModelError::Forward(format!("MoE: активация+квант: {e}")))?;
                    let part = QuantWeight::gemm_grouped(&down, &ph, &sh, &row_off, &seg_rows, g_rows, self.compute)
                        .map_err(|e| ModelError::Forward(format!("MoE: групповой GEMM down: {e}")))?;
                    parts.push(part);
                    g0 = g1;
                }
                if let Some(h) = bg_fetch.take() {
                    let _ = h.join();
                }
                Ok(())
            })?;
            if parts.len() == 1 {
                Ok(parts.pop().expect("одна часть"))
            } else {
                let refs: Vec<&Tensor> = parts.iter().collect();
                Tensor::cat(&refs, 0).map_err(|e| ModelError::Forward(format!("MoE: сборка групп: {e}")))
            }
        });
        // Эксперт из кэша оказался не NVFP4 (крайние слои по политике MXFP8):
        // групповой GEMM ему не подходит — остальные пути считают любой формат.
        let stacked = match stacked {
            Err(e) if e.to_string().contains(NOT_NVFP4_EXPERT) => return Ok(None),
            r => r?,
        };
        // Взвешивание, обратная перестановка и сумма по слотам — одно ядро.
        let inverse = Tensor::from_vec::<_, u32>(inverse, vec![t * k], self.device)
            .map_err(|e| ModelError::Forward(format!("MoE: обратные индексы: {e}")))?;
        let pair_w = Tensor::from_vec::<_, f32>(weights.to_vec(), vec![t * k], self.device)
            .map_err(|e| ModelError::Forward(format!("MoE: веса пар: {e}")))?;
        let mixed = stage("moe:scatter", || {
            stacked
                .moe_combine(&inverse, &pair_w, k)
                .map_err(|e| ModelError::Forward(format!("MoE: сборка выхода: {e}")))
        })?;
        let _ = h;
        let mixed = self.to_compute(mixed)?;
        let out = match &self.shared {
            Some(shared) => {
                let s = stage("moe:shared", || self.shared_forward(shared, x))?;
                mixed
                    .add(&s)
                    .map_err(|e| ModelError::Forward(format!("MoE: shared expert: {e}")))?
            }
            None => mixed,
        };
        Ok(Some(out))
    }

    /// Декод горстки токенов: все пары «токен × выбранный эксперт» считаются
    /// двумя батчевыми GEMV вместо пары умножений на каждого. На слой это
    /// четыре запуска ядер вместо трёх десятков, а именно они, а не
    /// арифметика, и определяют время шага. `None` — путь неприменим (не
    /// NVFP4, нет перемешанной копии весов, неподходящие формы), вызывающий
    /// считает как раньше.
    fn forward_pairs_batched(
        &self,
        x: &Tensor,
        experts: &[u32],
        weights: &[f32],
    ) -> Result<Option<Tensor>, ModelError> {
        if self.cache.is_none() && matches!(self.experts, ExpertStore::Lazy { .. }) {
            return Ok(None);
        }
        let t = x.dims()[0];
        let k = self.cfg.num_experts_per_tok;
        if experts.len() != t * k {
            return Ok(None);
        }

        let pairs: Vec<usize> = (0..experts.len()).collect();
        let Some(mixed) = self.batched_pairs(x, experts, weights, &pairs, t, k)? else {
            return Ok(None);
        };
        let mixed = self.to_compute(mixed)?;

        if let Some(cache) = &self.cache {
            cache.note_batch(true);
        }
        Ok(Some(match &self.shared {
            Some(shared) => {
                let s = self.shared_forward(shared, x)?;
                mixed
                    .add(&s)
                    .map_err(|e| ModelError::Forward(format!("MoE: shared expert: {e}")))?
            }
            None => mixed,
        }))
    }

    /// Сумма по указанным парам «токен × эксперт»: два батчевых GEMV и фьюз
    /// swiglu между ними. `None` — путь неприменим (не NVFP4, нет перемешанной
    /// копии весов, неподходящие формы).
    #[allow(clippy::too_many_arguments)]
    fn batched_pairs(
        &self,
        x: &Tensor,
        experts: &[u32],
        weights: &[f32],
        pairs: &[usize],
        t: usize,
        k: usize,
    ) -> Result<Option<Tensor>, ModelError> {
        // Резидентная MoE (эксперты уже на карте) батчу тоже годится: кэш
        // нужен только чтобы поднять эксперта при промахе. Без этой ветки
        // decode шёл по одному GEMV на эксперта — 480 запусков ядер на токен.
        enum Picked<'a> {
            Cached(Vec<Arc<Expert>>),
            Resident(Vec<&'a Expert>),
        }
        let picked = match (&self.cache, &self.experts) {
            (Some(cache), _) => {
                let mut out = Vec::with_capacity(pairs.len());
                for p in pairs {
                    out.push(self.resident_expert(experts[*p] as usize, cache)?);
                }
                Picked::Cached(out)
            }
            (None, ExpertStore::Resident(all)) => {
                let mut out = Vec::with_capacity(pairs.len());
                for p in pairs {
                    let idx = experts[*p] as usize;
                    out.push(
                        all.get(idx)
                            .ok_or_else(|| ModelError::Forward(format!("MoE: нет эксперта {idx}")))?,
                    );
                }
                Picked::Resident(out)
            }
            (None, ExpertStore::Lazy { .. }) => return Ok(None),
        };
        let picked: Vec<&Expert> = match &picked {
            Picked::Cached(v) => v.iter().map(|e| e.as_ref()).collect(),
            Picked::Resident(v) => v.clone(),
        };
        // Перемешанная копия нужна батчу; обычно её строит первое умножение,
        // но эксперт мог попасть в кэш и без него — тогда строим здесь, это
        // однократная работа на эксперта.
        let mut ready = true;
        for e in &picked {
            for w in [e.gate_up.quant_weight(), e.down.quant_weight()] {
                match w {
                    Some(w) if w.dtype() == DType::NVFP4 => {
                        // `ensure_shuffled` — no-op без FP4 MMA (копия так и
                        // остаётся `None`), поэтому проверяем результат, а не
                        // только ошибку.
                        if w.shuffled().is_none()
                            && (w.ensure_shuffled().is_err() || w.shuffled().is_none())
                        {
                            ready = false;
                        }
                    }
                    _ => ready = false,
                }
            }
        }
        let parts = if ready {
            let Some(parts) = self.batched_pairs_nvfp4(x, &picked, pairs, k)? else {
                if let Some(cache) = &self.cache {
                    cache.note_batch(false);
                }
                return Ok(None);
            };
            parts
        } else {
            // Без перемешанных NVFP4-копий (карта без FP4 MMA, одноблобные
            // форматы SQ/ggml): портируемый батч — GEMV с деквантом в
            // регистрах по плотной активации, swiglu между ними.
            let Some(parts) = self.batched_pairs_generic(x, &picked, pairs, k)? else {
                if let Some(cache) = &self.cache {
                    cache.note_batch(false);
                }
                return Ok(None);
            };
            parts
        };

        if pairs.len() < t * k {
            // Неполный набор пар (гибридный CPU+GPU декод): собираем вклад GPU
            // по слотам токенов одним ядром `moe_combine` (у CPU-пар вес 0).
            let mut inv = vec![0u32; t * k];
            let mut pw = vec![0.0f32; t * k];
            for (slot_i, &p) in pairs.iter().enumerate() {
                inv[p] = slot_i as u32;
                pw[p] = weights[p];
            }
            let inv_t = Tensor::from_vec::<_, u32>(inv, vec![t * k], self.device)
                .map_err(|e| ModelError::Forward(format!("MoE: обратные индексы: {e}")))?;
            let pw_t = Tensor::from_vec::<_, f32>(pw, vec![t * k], self.device)
                .map_err(|e| ModelError::Forward(format!("MoE: веса роутера: {e}")))?;
            let summed = parts
                .moe_combine(&inv_t, &pw_t, k)
                .map_err(|e| ModelError::Forward(format!("MoE: сборка GPU-пар: {e}")))?;
            return Ok(Some(summed));
        }
        let scale: Vec<f32> = pairs.iter().map(|p| weights[*p]).collect();
        if pairs.len() == t * k {
            let w32 = Tensor::from_vec::<_, f32>(scale.clone(), vec![pairs.len()], self.device)
                .map_err(|e| ModelError::Forward(format!("MoE: веса роутера: {e}")))?;
            match parts.weighted_rows_sum_fused(&w32, t, k) {
                Ok(s) => return Ok(Some(s)),
                Err(SynError::Unsupported(_)) | Err(SynError::NonContiguous) => {}
                Err(e) => return Err(ModelError::Forward(format!("MoE: сумма по экспертам: {e}"))),
            }
        }
        let scale = Tensor::from_vec::<_, f32>(scale, vec![pairs.len(), 1], self.device)
            .and_then(|s| s.to_dtype(parts.dtype()))
            .map_err(|e| ModelError::Forward(format!("MoE: веса роутера: {e}")))?;
        let scaled = parts
            .broadcast_mul(&scale)
            .map_err(|e| ModelError::Forward(format!("MoE: взвешивание: {e}")))?;
        // Слагаемые пары ложатся на свой токен: при одном токене это просто
        // сумма всех строк, иначе пары идут полными группами по k.
        let summed = if t == 1 {
            scaled
                .sum([0usize])
                .and_then(|m| m.reshape((1, self.cfg.hidden_size)))
                .map_err(|e| ModelError::Forward(format!("MoE: сумма по экспертам: {e}")))?
        } else {
            scaled
                .reshape((t, k, self.cfg.hidden_size))
                .and_then(|m| m.sum([1usize]))
                .and_then(|m| m.reshape((t, self.cfg.hidden_size)))
                .map_err(|e| ModelError::Forward(format!("MoE: сумма по экспертам: {e}")))?
        };
        Ok(Some(summed))
    }

    /// Нативный батч NVFP4 (Blackwell): пред-квантованная активация, батчевый
    /// GEMV по перемешанным копиям, фьюз swiglu → квант, второй батч.
    fn batched_pairs_nvfp4(
        &self,
        x: &Tensor,
        picked: &[&Expert],
        pairs: &[usize],
        k: usize,
    ) -> Result<Option<Tensor>, ModelError> {

        let xf = if x.dtype() == DType::F16 { x.clone() } else { to_f16(x)? };
        let Ok((packed_x, scales_x)) = xf.nvfp4_quantize_act() else {
            return Ok(None);
        };
        let gate_up: Vec<&QuantWeight> =
            picked.iter().map(|e| e.gate_up.quant_weight().unwrap()).collect();
        let acts: Vec<(&Tensor, &Tensor)> = (0..picked.len()).map(|_| (&packed_x, &scales_x)).collect();
        // Пары идут в порядке `токен * k + слот`, поэтому строка активации у
        // пары — её номер, делённый на число экспертов на токен.
        let rows: Vec<usize> = pairs.iter().map(|p| p / k).collect();
        let Ok(gu) = QuantWeight::gemv_batched(&gate_up, &acts, &rows) else {
            return Ok(None);
        };

        // Фьюз «активация + квантование» есть только для silu. У gelu (Gemma-4)
        // считаем теми же ядрами по отдельности: это всё равно один проход на
        // слой, а не на эксперта.
        let quantized = match self.cfg.activation {
            Activation::Silu => gu.silu_mul_quant_nvfp4(1.0).ok(),
            Activation::GeluTanh | Activation::SwigluOai | Activation::SiluClamp(_) | Activation::Relu2Clamp(_) => {
                let h = self.swiglu(&gu)?;
                let h = if h.dtype() == DType::F16 { h } else { to_f16(&h)? };
                h.nvfp4_quantize_act().ok()
            }
        };
        let Some((packed_h, scales_h)) = quantized else {
            return Ok(None);
        };
        let down: Vec<&QuantWeight> = picked.iter().map(|e| e.down.quant_weight().unwrap()).collect();
        let acts: Vec<(&Tensor, &Tensor)> =
            (0..picked.len()).map(|_| (&packed_h, &scales_h)).collect();
        let rows: Vec<usize> = (0..picked.len()).collect();
        let Ok(parts) = QuantWeight::gemv_batched(&down, &acts, &rows) else {
            return Ok(None);
        };
        Ok(Some(parts))
    }

    /// Портируемый батч (любой квант-формат, любая карта sm_80+): два
    /// батчевых GEMV с плотной активацией (F16/BF16) и swiglu между ними.
    /// `None` — веса не квантованы или разнородны.
    fn batched_pairs_generic(
        &self,
        x: &Tensor,
        picked: &[&Expert],
        pairs: &[usize],
        k: usize,
    ) -> Result<Option<Tensor>, ModelError> {
        let mut gate_up: Vec<&QuantWeight> = Vec::with_capacity(picked.len());
        let mut down: Vec<&QuantWeight> = Vec::with_capacity(picked.len());
        for e in picked {
            match (e.gate_up.quant_weight(), e.down.quant_weight()) {
                (Some(g), Some(d)) => {
                    gate_up.push(g);
                    down.push(d);
                }
                _ => return Ok(None),
            }
        }
        let xa = if matches!(x.dtype(), DType::F16 | DType::BF16) { x.clone() } else { to_f16(x)? };
        let xa = if xa.is_contiguous() {
            xa
        } else {
            xa.contiguous().map_err(|e| ModelError::Forward(e.to_string()))?
        };
        let rows: Vec<usize> = pairs.iter().map(|p| p / k).collect();
        let gu = match QuantWeight::gemv_batched_dense(&gate_up, &xa, &rows) {
            Ok(t) => t,
            Err(SynError::Unsupported(_)) => return Ok(None),
            Err(e) => return Err(ModelError::Forward(format!("MoE: батч gate_up: {e}"))),
        };
        let h = self.swiglu(&gu)?;
        let h = if h.is_contiguous() {
            h
        } else {
            h.contiguous().map_err(|e| ModelError::Forward(e.to_string()))?
        };
        let rows: Vec<usize> = (0..picked.len()).collect();
        match QuantWeight::gemv_batched_dense(&down, &h, &rows) {
            Ok(t) => Ok(Some(t)),
            Err(SynError::Unsupported(_)) => Ok(None),
            Err(e) => Err(ModelError::Forward(format!("MoE: батч down: {e}"))),
        }
    }

    /// Поднять на устройство всех экспертов чанка, которых там ещё нет.
    /// Промахи читаются параллельно: у ленивого источника это страничные
    /// промахи mmap, и одна очередь к NVMe заметно медленнее нескольких.
    fn prefetch(&self, experts: &[u32], weights: &[f32], prepare_batch: bool) {
        if let Some(job) = self.fetch_job(experts, weights, prepare_batch) {
            job.run();
        }
    }

    fn fetch_job(&self, experts: &[u32], weights: &[f32], prepare_batch: bool) -> Option<FetchJob> {
        let cache = self.cache.as_ref()?;
        let ExpertStore::Lazy { source, .. } = &self.experts else {
            return None;
        };
        // Клапан отсекает экспертов ещё до подкачки: тянуть с диска того, чьи
        // пары всё равно будут отброшены, незачем.
        let mut wanted: Vec<u32> = experts
            .iter()
            .zip(weights)
            .filter(|(_, w)| **w >= self.cfg.skip_below)
            .map(|(e, _)| *e)
            .collect();
        wanted.sort_unstable();
        wanted.dedup();
        let missing: Vec<u32> = wanted
            .into_iter()
            .filter(|e| !cache.contains((self.layer_id, *e as usize)))
            .collect();
        if missing.is_empty() {
            return None;
        }
        Some(FetchJob {
            source: source.clone(),
            cache: cache.clone(),
            layer_id: self.layer_id,
            prepare_batch,
            missing,
        })
    }

    /// Стоит ли пропустить эксперта: только при включённом оффлоаде, когда его
    /// нет на устройстве и все его пары в чанке весят меньше порога.
    fn skip_expert(&self, expert: usize, pairs: &[u32], weights: &[f32]) -> bool {
        if self.cfg.skip_below <= 0.0 {
            return false;
        }
        let Some(cache) = &self.cache else { return false };
        if pairs.iter().any(|p| weights[*p as usize] >= self.cfg.skip_below) {
            return false;
        }
        !cache.contains((self.layer_id, expert))
    }

    fn expert_forward(&self, expert: usize, x: &Tensor) -> Result<Tensor, ModelError> {
        match (&self.experts, &self.cache) {
            (ExpertStore::Resident(all), None) => {
                let host = all
                    .get(expert)
                    .ok_or_else(|| ModelError::Forward(format!("MoE: нет эксперта {expert}")))?;
                let gu = host.gate_up.forward(x)?;
                self.down_from_gate_up(&host.down, &gu, x.dims()[0])
            }
            (_, Some(cache)) => {
                let resident = self.resident_expert(expert, cache)?;
                let gu = resident.gate_up.forward(x)?;
                self.down_from_gate_up(&resident.down, &gu, x.dims()[0])
            }
            (ExpertStore::Lazy { .. }, None) => Err(ModelError::Forward(
                "MoE: ленивые эксперты без кэша — некуда их класть".into(),
            )),
        }
    }

    fn resident_expert(
        &self,
        expert: usize,
        cache: &Arc<ExpertCache>,
    ) -> Result<Arc<Expert>, ModelError> {
        let key = (self.layer_id, expert);
        if let Some(e) = cache.get(key) {
            return Ok(e);
        }
        // Веса эксперта живут отдельно от активаций: смешанные в одном пуле
        // мелкие веса и крупные буферы префилла дробят free-list, и уже через
        // несколько слоёв не находится непрерывного куска. И отдельно от
        // резидентных весов модели: вытеснение обязано возвращать память.
        let _experts_pool =
            synaptix_core::device::cuda::ExpertsAllocGuard::for_device(cache.device());
        let _staging = synaptix_core::device::cuda::PinnedStageGuard::new();
        let fetched = match &self.experts {
            ExpertStore::Resident(all) => {
                let host = all
                    .get(expert)
                    .ok_or_else(|| ModelError::Forward(format!("MoE: нет эксперта {expert}")))?;
                let pinned = cache._mirror.get().is_some();
                if pinned {
                    synaptix_core::device::cuda::set_pin_mirror(true);
                }
                let moved = host.to_device(cache.device());
                if pinned {
                    synaptix_core::device::cuda::set_pin_mirror(false);
                }
                moved?
            }
            ExpertStore::Lazy { source, count } => {
                if expert >= *count {
                    return Err(ModelError::Forward(format!("MoE: нет эксперта {expert}")));
                }
                let (gate_up, down) = source.fetch(self.layer_id, expert, cache.device())?;
                Expert { gate_up, down }
            }
        };
        for w in [fetched.gate_up.quant_weight(), fetched.down.quant_weight()] {
            if let Some(w) = w {
                w.mark_expert_pool();
            }
        }
        let e = Arc::new(fetched);
        cache.insert(key, e.clone());
        Ok(e)
    }

    /// Статистика попаданий в кэш резидентных экспертов (`None` — оффлоад выключен).
    pub fn cache_stats(&self) -> Option<ExpertCacheStats> {
        self.cache.as_ref().map(|c| c.stats())
    }

    /// Вторая половина эксперта: `silu(gate) · up`, затем проекция вниз. У
    /// NVFP4-веса это один фьюз вместо пяти ядер — активация сразу выходит
    /// квантованной, ровно в том виде, какой нужен GEMM'у.
    fn down_from_gate_up(
        &self,
        down: &QLinear,
        gate_up: &Tensor,
        m: usize,
    ) -> Result<Tensor, ModelError> {
        if down.quant_dtype() == Some(DType::NVFP4) && matches!(self.cfg.activation, Activation::Silu | Activation::GeluTanh) {
            let fused = match self.cfg.activation {
                Activation::Silu => gate_up.silu_mul_quant_nvfp4(1.0),
                _ => gate_up.gelu_tanh_mul_quant_nvfp4(1.0),
            };
            if let Ok((packed, scales)) = fused {
                return down.forward_prequant(&packed, &scales, m, self.compute);
            }
        }
        let h = self.swiglu(gate_up)?;
        down.forward(&h)
    }

    /// `gate_up: [m, 2I]` → `silu(gate) * up`; у эксперта без гейта
    /// (`[m, I]`) — сама активация.
    fn swiglu(&self, gate_up: &Tensor) -> Result<Tensor, ModelError> {
        if let Activation::Relu2Clamp(lim) = self.cfg.activation {
            return relu2_clamp(gate_up, lim as f32);
        }
        let i = self.cfg.moe_intermediate_size;
        let gate = gate_up
            .narrow(1, 0, i)
            .and_then(|t| t.contiguous())
            .map_err(|e| ModelError::Forward(format!("MoE: gate: {e}")))?;
        let up = gate_up
            .narrow(1, i, i)
            .and_then(|t| t.contiguous())
            .map_err(|e| ModelError::Forward(format!("MoE: up: {e}")))?;
        self.act_mul(&gate, &up)
    }

    /// Shared-эксперт на декоде (до 4 строк) двумя слитыми ядрами: веса из
    /// перемешанных NVFP4-копий, активации не квантуются. `None` — неприменимо.
    fn shared_forward_fused(&self, shared: &SharedExpert, x: &Tensor) -> Result<Option<Tensor>, ModelError> {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var("SYN_MOE_SHARED_FUSED").as_deref() != Ok("0")) {
            return Ok(None);
        }
        let t = x.dims()[0];
        // Слитое ядро умножает выход на sigmoid-гейт — у shared-эксперта без гейта его нет.
        if self.cfg.ext.shared_ungated {
            return Ok(None);
        }
        if t > 4 || !self.device.is_cuda() || x.dtype() != DType::F16 || self.compute != DType::F16 || self.cfg.activation != Activation::Silu || !x.is_contiguous() {
            return Ok(None);
        }
        let (Some(g), Some(u), Some(d)) = (shared.gate.quant_weight(), shared.up.quant_weight(), shared.down.quant_weight()) else { return Ok(None) };
        let (h, i) = (self.cfg.hidden_size, g.n());
        if [g, u, d].iter().any(|w| w.dtype() != DType::NVFP4) || g.k() != h || u.n() != i || u.k() != h || d.n() != h || d.k() != i {
            return Ok(None);
        }
        if shared.router.dtype() != DType::F32 || shared.router.numel() != h || !shared.router.is_contiguous() || h % 128 != 0 || i % 64 != 0 {
            return Ok(None);
        }
        for w in [g, u, d] {
            if w.ensure_shuffled().is_err() {
                return Ok(None);
            }
        }
        let (Some((gw, gs)), Some((uw, us)), Some((dw, ds))) = (g.shuffled_addr(), u.shuffled_addr(), d.shuffled_addr()) else { return Ok(None) };
        let ferr = |e: SynError| ModelError::Forward(format!("MoE shared (слитый): {e}"));
        let addr = |t: &Tensor| t.device_address().ok_or_else(|| ModelError::Forward("MoE shared: тензор не на карте".into()));
        let hbuf = Tensor::empty_uninit(vec![t, i], DType::F32, self.device).map_err(ferr)?;
        let sg = Tensor::empty_uninit(vec![t], DType::F32, self.device).map_err(ferr)?;
        let out = Tensor::empty_uninit(vec![t, h], DType::F16, self.device).map_err(ferr)?;
        let a = synaptix_core::backend::SeLaunch {
            x: addr(x)?,
            gate_w: gw,
            gate_s: gs,
            up_w: uw,
            up_s: us,
            down_w: dw,
            down_s: ds,
            router: addr(&shared.router)?,
            h: addr(&hbuf)?,
            sg: addr(&sg)?,
            out: addr(&out)?,
            rows: t as u32,
            hidden: h as u32,
            inter: i as u32,
            _pad: 0,
        };
        match synaptix_core::tensor::ops::moe_shared_fused(self.device, &a) {
            Ok(()) => Ok(Some(out)),
            Err(SynError::Unsupported(_)) => Ok(None),
            Err(e) => Err(ferr(e)),
        }
    }

    fn shared_forward(&self, shared: &SharedExpert, x: &Tensor) -> Result<Tensor, ModelError> {
        if let Some(y) = self.shared_forward_fused(shared, x)? {
            return Ok(y);
        }
        let (gate, up) = if x.rank() == 2
            && x.dims()[0] == 1
            && matches!(x.dtype(), DType::F16 | DType::BF16)
            && shared.gate.quant_dtype() == Some(DType::MXFP8)
            && shared.up.quant_dtype() == Some(DType::MXFP8)
        {
            let g_w = shared.gate.quant_weight().unwrap();
            let u_w = shared.up.quant_weight().unwrap();
            let inter = g_w.n();
            if let Ok((px, sx)) = x.mxfp8_quantize_act() {
                if let Ok((gu, _)) = Tensor::dec_gemv_grouped(&[g_w, u_w], &px, &sx, x.dtype(), None) {
                    (
                        gu.narrow(1, 0, inter).map_err(|e| ModelError::Forward(format!("MoE shared gate: {e}")))?,
                        gu.narrow(1, inter, u_w.n()).map_err(|e| ModelError::Forward(format!("MoE shared up: {e}")))?,
                    )
                } else {
                    (shared.gate.forward(x)?, shared.up.forward(x)?)
                }
            } else {
                (shared.gate.forward(x)?, shared.up.forward(x)?)
            }
        } else {
            (shared.gate.forward(x)?, shared.up.forward(x)?)
        };
        let h = self.act_mul(&gate, &up)?;
        let y = self.to_compute(shared.down.forward(&h)?)?;
        if self.cfg.ext.shared_ungated {
            return Ok(y);
        }
        let g = x
            .to_dtype(DType::F32)
            .and_then(|xf| xf.linear(&shared.router))
            .and_then(|l| l.sigmoid())
            .and_then(|l| l.to_dtype(y.dtype()))
            .map_err(|e| ModelError::Forward(format!("MoE: гейт shared expert'а: {e}")))?;
        y.broadcast_mul(&g)
            .map_err(|e| ModelError::Forward(format!("MoE: shared expert: {e}")))
    }

    fn to_compute(&self, t: Tensor) -> Result<Tensor, ModelError> {
        if t.dtype() == self.compute {
            return Ok(t);
        }
        t.to_dtype(self.compute)
            .map_err(|e| ModelError::Forward(format!("MoE: приведение к {:?}: {e}", self.compute)))
    }
}

// ── Доступ обучения ─────────────────────────────────────────────────────────
//
// Обучающий проход (`synaptix-llm-train`) считает MoE сам: роутер, эксперты и
// shared-эксперт заморожены, адаптеры — только на shared-эксперте. Отсюда он
// берёт веса: роутер, shared-эксперта и экспертов по одному (резидентных —
// займом, при оффлоаде — через кэш на карте).

/// Эксперт на время обучающего прохода.
pub enum TrainExpert<'a> {
    Borrowed(&'a Expert),
    Cached(Arc<Expert>),
}

impl TrainExpert<'_> {
    fn expert(&self) -> &Expert {
        match self {
            TrainExpert::Borrowed(e) => e,
            TrainExpert::Cached(e) => e,
        }
    }

    /// `[2I, H]`: первые `I` строк — gate, следующие `I` — up.
    pub fn gate_up(&self) -> &QLinear {
        &self.expert().gate_up
    }

    /// `[H, I]`.
    pub fn down(&self) -> &QLinear {
        &self.expert().down
    }
}

/// Shared-эксперт: SwiGLU-MLP и sigmoid-гейт его выхода.
pub struct SharedRefs<'a> {
    pub gate: &'a QLinear,
    pub up: &'a QLinear,
    pub down: &'a QLinear,
    /// `[1, H]` F32.
    pub gate_w: &'a Tensor,
}

impl MoeFfn {
    /// Умеет ли обучающий проход этот слой.
    pub fn train_check(&self) -> Result<(), ModelError> {
        if self.cfg.activation != Activation::Silu {
            return Err(ModelError::Build("обучение: MoE пока только со SwiGLU-экспертами".into()));
        }
        if self.cfg.per_expert_scale.is_some() {
            return Err(ModelError::Build("обучение: множители экспертов (Gemma-4) пока не поддержаны".into()));
        }
        if self.experts.count() != self.cfg.num_experts {
            return Err(ModelError::Build("обучение: число экспертов не совпало с конфигом".into()));
        }
        if let ExpertStore::Lazy { .. } = self.experts {
            if self.cache.is_none() {
                return Err(ModelError::Build("обучение: ленивые эксперты без кэша".into()));
            }
        }
        Ok(())
    }

    /// Роутер `[E, H]` F32.
    pub fn train_router(&self) -> &Tensor {
        &self.router
    }

    pub fn train_shared(&self) -> Option<SharedRefs<'_>> {
        self.shared.as_ref().map(|s| SharedRefs { gate: &s.gate, up: &s.up, down: &s.down, gate_w: &s.router })
    }

    /// Эксперт `id` на карте.
    pub fn train_expert(&self, id: usize) -> Result<TrainExpert<'_>, ModelError> {
        match (&self.experts, &self.cache) {
            (ExpertStore::Resident(all), None) => all
                .get(id)
                .map(TrainExpert::Borrowed)
                .ok_or_else(|| ModelError::Forward(format!("MoE: нет эксперта {id}"))),
            (_, Some(cache)) => self.resident_expert(id, cache).map(TrainExpert::Cached),
            (ExpertStore::Lazy { .. }, None) => Err(ModelError::Forward("MoE: ленивые эксперты без кэша".into())),
        }
    }

    /// Поднять в кэш сразу всех экспертов из `ids` (одной параллельной
    /// пачкой). Без оффлоада — ничего.
    pub fn train_prefetch(&self, ids: &[u32]) {
        if self.cache.is_some() {
            let ones = vec![1.0f32; ids.len()];
            self.prefetch(ids, &ones, false);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use synaptix_core::memory::expert_arena;

    /// Арена одна на процесс, и оба теста ниже меряют её целиком — значит
    /// идти они обязаны по одному, чем бы ни был занят `cargo test`.
    static ARENA: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Взять арену под тест и начать с чистого листа.
    fn arena_guard() -> std::sync::MutexGuard<'static, ()> {
        let g = ARENA.lock().unwrap_or_else(|e| e.into_inner());
        expert_arena::release_empty(0);
        g
    }

    /// Эксперт под MXFP8: `[2I, H]` и `[H, I]` при H=1024, I=512 — около
    /// полутора мегабайт, как у настоящего Qwen4Exp.
    const H: usize = 1024;
    const I: usize = 512;

    fn quantized(n: usize, k: usize, device: Device) -> QLinear {
        let w = Tensor::zeros(vec![n, k], DType::F16, device).expect("zeros");
        QLinear::build(w, DType::MXFP8, DType::F16).expect("quantize")
    }

    fn expert(device: Device) -> Expert {
        Expert { gate_up: quantized(2 * I, H, device), down: quantized(H, I, device) }
    }

    /// Арена не имеет права расти вслед за ПОТОКОМ экспертов — только вслед
    /// за тем, сколько их живёт разом.
    ///
    /// На живой сессии кэш держал 0.94 ГБ резидентов, а пул экспертов —
    /// 16.5 ГБ: bump раздавал новые адреса на каждую подкачку (45 тысяч за
    /// ход), освобождённые слоты не переиспользовались, и slab'ы не пустели
    /// целиком. VRAM кончалась, аллокатор звал `reclaim`, тот ронял ёмкость
    /// до минимума — и кэш переставал кэшировать.
    #[test]
    fn arena_tracks_residents_not_the_stream_of_fetches() {
        let _arena = arena_guard();
        synaptix_kernels_cpu::ensure_registered();
        synaptix_kernels_cuda::ensure_registered();
        let device = Device::Cuda(0);
        if synaptix_core::device::cuda::mem_info(0).is_err() {
            eprintln!("CUDA недоступна — тест пропущен");
            return;
        }
        if !expert_arena::enabled() {
            eprintln!("арена выключена через SYN_EXPERT_ARENA — тест пропущен");
            return;
        }

        // Ёмкости хватает на ~170 резидентов, а прогоняем 600: вытеснение
        // идёт всё время, как на префилле.
        const CAP: usize = 256 << 20;
        let cache = ExpertCache::new(device, CAP);
        {
            let _pool = synaptix_core::device::cuda::ExpertsAllocGuard::for_device(device);
            for i in 0..600usize {
                cache.insert((0, i), Arc::new(expert(device)));
            }
        }
        let _ = synaptix_core::device::cuda::synchronize_all(0);
        let st = expert_arena::stats();
        eprintln!(
            "резидентов {} на {} МБ; арена держит {} МБ в {} slab'ах",
            cache.stats().resident,
            cache.used_bytes() / (1024 * 1024),
            st.reserved / (1024 * 1024),
            st.slabs,
        );
        assert!(
            cache.used_bytes() <= CAP,
            "кэш перерос ёмкость: {} МБ при потолке {} МБ",
            cache.used_bytes() / (1024 * 1024),
            CAP / (1024 * 1024)
        );
        assert!(
            st.reserved <= CAP + 2 * expert_arena::slab_bytes(),
            "арена раздулась до {} МБ при кэше в {} МБ — освобождённые слоты \
             не переиспользуются",
            st.reserved / (1024 * 1024),
            CAP / (1024 * 1024)
        );
        drop(cache);
        expert_arena::release_empty(0);
    }

    /// Вытеснение обязано возвращать память драйверу, а не только «по учёту».
    ///
    /// Пока кэш вытеснял по одному, освобождённые эксперты оставались
    /// вперемешку с живыми, и `cuMemPoolTrimTo` не отдавал драйверу ничего:
    /// на живой сессии кэш «ужимался» 13 → 9.4 ГБ, а `cuMemGetInfo` показывал
    /// 40 МБ свободных, и префилл падал с OOM. Теперь единица вытеснения —
    /// slab арены.
    #[test]
    fn eviction_returns_vram_to_the_driver() {
        let _arena = arena_guard();
        synaptix_kernels_cpu::ensure_registered();
        synaptix_kernels_cuda::ensure_registered();
        let device = Device::Cuda(0);
        if synaptix_core::device::cuda::mem_info(0).is_err() {
            eprintln!("CUDA недоступна — тест пропущен");
            return;
        }
        if !expert_arena::enabled() {
            eprintln!("арена выключена через SYN_EXPERT_ARENA — тест пропущен");
            return;
        }

        // Ёмкости хватает на всех: вытеснения на вставке быть не должно.
        let cache = ExpertCache::new(device, 4 << 30);
        let mut expected = 0usize;
        {
            let _pool = synaptix_core::device::cuda::ExpertsAllocGuard::for_device(device);
            for i in 0..384usize {
                let e = expert(device);
                expected = e.bytes();
                cache.insert((0, i), Arc::new(e));
            }
        }
        let _ = synaptix_core::device::cuda::synchronize_all(0);
        let before = expert_arena::stats();
        assert!(
            before.slabs >= 2,
            "ожидали несколько slab'ов под {} экспертов по {} КБ, получили {}",
            384,
            expected / 1024,
            before.slabs
        );
        let (free_before, _) = synaptix_core::device::cuda::mem_info(0).expect("mem_info");

        // Просим кэш ужаться вдвое — ровно то, что делает `fit_to_vram` перед
        // префиллом следующего хода.
        cache.trim_to(cache.used_bytes() / 2);
        let (free_after, _) = synaptix_core::device::cuda::mem_info(0).expect("mem_info");
        let returned = free_after.saturating_sub(free_before);
        let after = expert_arena::stats();
        eprintln!(
            "slab'ов {} → {}; кэш держит {} МБ; драйверу вернулось {} МБ",
            before.slabs,
            after.slabs,
            cache.used_bytes() / (1024 * 1024),
            returned / (1024 * 1024),
        );

        assert!(
            after.slabs < before.slabs,
            "вытеснение не освободило ни одного slab'а: {} → {}",
            before.slabs,
            after.slabs
        );
        assert!(
            returned >= expert_arena::slab_bytes(),
            "драйверу вернулось {} МБ — меньше одного slab'а",
            returned / (1024 * 1024)
        );
        drop(cache);
        expert_arena::release_empty(0);
    }
}

/// `SYN_MOE_SEGMENTED=0` — читается один раз (проверка на каждом MoE-слое).
/// `SYN_MOE_GROUPED_DENSE=0` — префилл портируемой таблицы прежним циклом
/// по экспертам (A/B и отладка).
/// `SYN_MOE_PLAIN_TABLES=0` — без таблиц плотных экспертов (прежний хост-путь декода).
fn plain_tables_off() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("SYN_MOE_PLAIN_TABLES").as_deref() == Ok("0"))
}

fn moe_grouped_dense_off() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("SYN_MOE_GROUPED_DENSE").as_deref() == Ok("0"))
}

/// `SYN_MOE_FP8=0` — групповой GEMM портируемой таблицы на BF16/F16 MMA даже
/// там, где есть FP8 MMA (A/B точности и скорости).
fn moe_fp8_off() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("SYN_MOE_FP8").as_deref() == Ok("0"))
}

fn moe_segmented_off() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("SYN_MOE_SEGMENTED").is_ok_and(|v| v == "0"))
}

thread_local! {
    /// Выбор роутера на последнем одиночном токене (для замеров предсказания).
    static LAST_ROUTE: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Выбор роутера на последнем одиночном токене этого потока.
pub fn last_route() -> Vec<u32> {
    LAST_ROUTE.with(|c| c.borrow().clone())
}

/// Трасса маршрутизации декода: `SYN_MOE_ROUTE_TRACE=<файл>` — на каждый
/// одиночный токен пишется запись «слой (u16), k экспертов (u16)». По ней
/// офлайн считаются попадания разных политик кэша экспертов.
pub mod route_trace {
    use std::io::Write;
    use std::sync::{Mutex, OnceLock};

    fn sink() -> Option<&'static Mutex<std::io::BufWriter<std::fs::File>>> {
        static SINK: OnceLock<Option<Mutex<std::io::BufWriter<std::fs::File>>>> = OnceLock::new();
        SINK.get_or_init(|| {
            let path = std::env::var("SYN_MOE_ROUTE_TRACE").ok()?;
            let f = std::fs::OpenOptions::new().create(true).append(true).open(path).ok()?;
            Some(Mutex::new(std::io::BufWriter::new(f)))
        })
        .as_ref()
    }

    pub fn record(layer: usize, experts: &[u32]) {
        let Some(sink) = sink() else { return };
        let Ok(mut w) = sink.lock() else { return };
        let mut buf = Vec::with_capacity(2 + 2 * experts.len());
        buf.extend_from_slice(&(layer as u16).to_le_bytes());
        for e in experts {
            buf.extend_from_slice(&(*e as u16).to_le_bytes());
        }
        let _ = w.write_all(&buf);
        let _ = w.flush();
    }
}

/// Сверка zero-copy с прежним путём (`SYN_ZC_CHECK=1`, отладка).
/// До скольких строк MoE считает пары «токен × эксперт» без синхронизации
/// (`forward_zc`); больше — группами по экспертам (`forward_zc_prefill`),
/// где каждый эксперт читается один раз. `SYN_ZC_DECODE_ROWS` (4).
fn zc_decode_rows() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("SYN_ZC_DECODE_ROWS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8))
}

fn zc_check() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("SYN_ZC_CHECK").as_deref() == Ok("1"))
}

/// Упреждающая подкачка zero-copy: `SYN_ZC_PREFETCH=<k>[,<бюджет промахов на строку>]`
/// (k = 0 — выключено).
fn zc_prefetch_cfg() -> (usize, usize) {
    static V: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let s = std::env::var("SYN_ZC_PREFETCH").unwrap_or_default();
        let mut it = s.split(',').map(|v| v.trim().parse::<usize>().ok());
        let k = it.next().flatten().unwrap_or(0).min(64);
        let b = it.next().flatten().unwrap_or(3);
        (k, b)
    })
}
