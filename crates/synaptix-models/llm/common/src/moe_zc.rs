//! Декод MoE без синхронизации с хостом (zero-copy).
//!
//! Обычный путь на каждом слое читает выбор роутера на хост, подкачивает
//! промахи и только потом считает: 48 синхронизаций на токен, карта простаивает
//! треть времени. Здесь всё на карте:
//!
//! 1. роутер → top-k → softmax;
//! 2. кэш экспертов слоя — слоты VRAM с политикой «часов» (`zc_lru`): эксперт
//!    либо в слоте, либо его блоб читается из закреплённого зеркала RAM прямо
//!    в слот вытесненного (`zc_copy`, широкие загрузки ~46 ГБ/с — как DMA);
//! 3. индексные GEMV gate_up / down по адресам пар.
//!
//! Хост в шаге не участвует вовсе; затравка слотов — частоты выбора на
//! префилле. Форматы ([`zc_format`]):
//!
//! - одноблобные (IQ3_S-128, SQ, типы ggml): блоб эксперта в зеркале байт в
//!   байт тот, что читает ядро; слот — `[gate_up | down]`;
//! - с раздельными масштабами (NVFP4, MXFP8): два блоба на матрицу, слот —
//!   `[gu_packed | gu_scales | dn_packed | dn_scales]`. NVFP4 читается в
//!   натуральной раскладке packed (зеркало — [`crate::expert_mirror::mirror_ranges_natural`],
//!   не перемешанное), масштабы — тайловые E4M3; MXFP8 — `[N, K]` + E8M0
//!   `[N, K/32]`. Таблицы шага несут адреса и packed, и масштабов
//!   ([`ExpertTable::from_tensors_dense`]), GEMV — ядра `GEMV_SYN`.
//!
//! # Подключение из своей модели (без [`crate::moe::MoeFfn`])
//!
//! ```ignore
//! use synaptix_llm_common::moe_zc::{ExpertBlobs, ZcLayer, ZcPool};
//! // 1. Пул на модель: слотов на слой (сколько VRAM отдать кэшу экспертов).
//! let pool = ZcPool::new(device);
//! pool.set_slots_per_layer(64);
//! // 2. Адреса экспертов слоя в закреплённой RAM: из зеркала бандла
//! //    (`BundleExperts::blob_addrs4`, зеркало `mirror_ranges_natural`) или
//! //    из своих pinned-буферов (`ExpertBlobs { gu, gu_s, dn, dn_s }`).
//! let blobs: Vec<ExpertBlobs> = (0..experts).map(|e| src.blob_addrs4(layer, e)).collect::<Option<_>>()?;
//! let zc = ZcLayer::build_from_blobs(&blobs, DType::NVFP4, (2 * inter, hidden), (hidden, inter), &pool, None)?
//!     .expect("слотов/зеркала хватает");
//! // 3. Шаг: свой роутинг даёт idx (U32 [pairs] на карте) → кэш на карте
//! //    обновлён, промахи скопированы → таблицы по ПАРАМ (не по экспертам).
//! let (gu_t, dn_t, iota) = zc.stage(&pool, &idx)?;
//! let gu = gu_t.gemv_indexed_dense(&iota, &x_rows, true)?;   // [pairs, 2·inter]
//! let h = swiglu(&gu);                                       // своя активация
//! let rows = dn_t.gemv_indexed_dense(&iota, &h, true)?;      // [pairs, hidden]
//! // Веса пар, alpha эксперта и т. п. модель применяет сама по своему idx.
//! ```
//!
//! Таблицы `gu_t`/`dn_t` индексируются номером пары (`iota`), а не
//! эксперта: запись `p` — адрес эксперта `idx[p]` (слот VRAM или RAM).
//! Шаг ставится только в default-стрим, хост не синхронизируется — годится
//! для захвата CUDA-графом (адреса таблиц стабильны, пока
//! [`ZC_GENERATION`] не изменилось).

use std::sync::{Arc, Mutex};

use synaptix_core::backend::ZcLaunch;
use synaptix_core::device::cuda::LoaderDone;
use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::quant::ExpertTable;
use synaptix_core::tensor::Tensor;

use crate::model::ModelError;
use crate::moe::ExpertSource;

fn zerr(what: impl std::fmt::Display) -> ModelError {
    ModelError::Forward(format!("zero-copy: {what}"))
}

fn addr(t: &Tensor) -> Result<u64, ModelError> {
    t.device_address().ok_or_else(|| zerr("тензор не на карте"))
}

/// Формат годится для zero-copy: одноблобный или с раздельными масштабами
/// (NVFP4, MXFP8).
pub fn zc_format(dtype: DType) -> bool {
    dtype.is_block_quant() || matches!(dtype, DType::NVFP4 | DType::MXFP8)
}

/// Адреса блобов эксперта в закреплённой RAM (единая адресация: ядра читают
/// их напрямую). `gu_s`/`dn_s` — масштабы у NVFP4/MXFP8; у одноблобных
/// форматов 0 (не читаются). Все адреса выровнены на 16.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExpertBlobs {
    pub gu: u64,
    pub gu_s: u64,
    pub dn: u64,
    pub dn_s: u64,
}

impl ExpertBlobs {
    /// Адреса по срезам mmap, покрытым закреплённым зеркалом
    /// (`mirror_addr`). `None` — какой-то срез не в зеркале (или зеркало
    /// ещё не догнало его, или хранит его перемешанным).
    pub fn from_mirror(gu: &[u8], gu_s: Option<&[u8]>, dn: &[u8], dn_s: Option<&[u8]>) -> Option<Self> {
        use synaptix_core::device::cuda::mirror_addr;
        let opt = |b: Option<&[u8]>| match b {
            Some(b) => mirror_addr(b),
            None => Some(0),
        };
        Some(Self { gu: mirror_addr(gu)?, gu_s: opt(gu_s)?, dn: mirror_addr(dn)?, dn_s: opt(dn_s)? })
    }
}

/// Общее для слоёв: размер пула слотов и тождественные индексы.
/// Поколение слотов zero-copy: растёт при каждой сборке и роспуске слоя.
/// Захваченные CUDA-графы шага декода помнят адреса таблиц слоя и годятся,
/// пока поколение то же.
pub static ZC_GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub struct ZcSlot {
    pub layer: Mutex<Option<ZcLayer>>,
    pub seed: Mutex<Vec<f32>>,
    pub retry: std::sync::atomic::AtomicUsize,
    held_bytes: std::sync::atomic::AtomicUsize,
}

impl ZcSlot {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            layer: Mutex::new(None),
            seed: Mutex::new(Vec::new()),
            retry: std::sync::atomic::AtomicUsize::new(0),
            held_bytes: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    pub fn held_bytes(&self) -> usize {
        self.held_bytes.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn store_layer(&self, guard: &mut Option<ZcLayer>, built: ZcLayer) {
        self.held_bytes.store(built.device_bytes(), std::sync::atomic::Ordering::Relaxed);
        *guard = Some(built);
        ZC_GENERATION.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn release(&self) -> usize {
        let Ok(mut g) = self.layer.lock() else { return 0 };
        let taken = g.take();
        let freed = if let Some(l) = &taken {
            let bytes = self.held_bytes.swap(0, std::sync::atomic::Ordering::Relaxed);
            ZC_GENERATION.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if let Ok(mut seed) = self.seed.lock() {
                *seed = l.counts().to_vec();
            }
            bytes
        } else {
            0
        };
        self.retry.store(0, std::sync::atomic::Ordering::Relaxed);
        drop(g);
        drop(taken);
        freed
    }

    pub fn try_release(&self) -> usize {
        let Ok(mut g) = self.layer.try_lock() else { return 0 };
        let taken = g.take();
        let freed = if let Some(l) = &taken {
            let bytes = self.held_bytes.swap(0, std::sync::atomic::Ordering::Relaxed);
            ZC_GENERATION.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if let Ok(mut seed) = self.seed.try_lock() {
                *seed = l.counts().to_vec();
            }
            bytes
        } else {
            0
        };
        self.retry.store(0, std::sync::atomic::Ordering::Relaxed);
        drop(g);
        drop(taken);
        freed
    }
}

pub struct ZcPool {
    pub device: Device,
    slots_per_layer: std::sync::atomic::AtomicUsize,
    min_slots: std::sync::atomic::AtomicUsize,
    reset_slots_on_reclaim: std::sync::atomic::AtomicBool,
    iota: Mutex<Vec<Option<Tensor>>>,
    prefill_staging: Mutex<Option<Tensor>>,
    slots: Mutex<Vec<std::sync::Weak<ZcSlot>>>,
}

impl ZcPool {
    pub fn new(device: Device) -> Arc<Self> {
        let me = Arc::new(Self {
            device,
            slots_per_layer: Default::default(),
            min_slots: 64.into(),
            reset_slots_on_reclaim: std::sync::atomic::AtomicBool::new(false),
            iota: Mutex::new(Vec::new()),
            prefill_staging: Mutex::new(None),
            slots: Mutex::new(Vec::new()),
        });
        if device.is_cuda() {
            let dyn_ref: Arc<dyn synaptix_core::memory::reclaim::Reclaimable> = me.clone();
            synaptix_core::memory::reclaim::register(&dyn_ref);
        }
        me
    }

    pub fn set_reset_slots_on_reclaim(&self, v: bool) {
        self.reset_slots_on_reclaim.store(v, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn register_slot(&self) -> Arc<ZcSlot> {
        let slot = ZcSlot::new();
        if let Ok(mut g) = self.slots.lock() {
            g.retain(|w| w.strong_count() > 0);
            g.push(Arc::downgrade(&slot));
        }
        slot
    }

    pub fn held_bytes(&self) -> usize {
        let slots_bytes: usize = match self.slots.try_lock() {
            Ok(g) => g.iter().filter_map(|w| w.upgrade()).map(|s| s.held_bytes()).sum(),
            Err(_) => 0,
        };
        let staging_bytes = match self.prefill_staging.try_lock() {
            Ok(g) => g.as_ref().map(|t| t.numel()).unwrap_or(0),
            Err(_) => 0,
        };
        slots_bytes + staging_bytes
    }

    pub fn release_all(&self) -> usize {
        let live: Vec<Arc<ZcSlot>> = match self.slots.lock() {
            Ok(mut g) => {
                g.retain(|w| w.strong_count() > 0);
                g.iter().filter_map(|w| w.upgrade()).collect()
            }
            Err(_) => Vec::new(),
        };
        let mut freed = 0usize;
        for s in live {
            freed += s.release();
        }
        if let Ok(mut st) = self.prefill_staging.lock() {
            if let Some(t) = st.take() {
                freed += t.numel();
            }
        }
        if self.reset_slots_on_reclaim.load(std::sync::atomic::Ordering::Relaxed) {
            self.set_slots_per_layer(0);
        }
        freed
    }

    pub fn try_release_all(&self) -> usize {
        let live: Vec<Arc<ZcSlot>> = match self.slots.try_lock() {
            Ok(mut g) => {
                g.retain(|w| w.strong_count() > 0);
                g.iter().filter_map(|w| w.upgrade()).collect()
            }
            Err(_) => return 0,
        };
        let mut freed = 0usize;
        for s in live {
            freed += s.try_release();
        }
        if let Ok(mut st) = self.prefill_staging.try_lock() {
            if let Some(t) = st.take() {
                freed += t.numel();
            }
        }
        if freed > 0 && self.reset_slots_on_reclaim.load(std::sync::atomic::Ordering::Relaxed) {
            self.set_slots_per_layer(0);
        }
        freed
    }

    pub fn prefill_staging(&self, bytes: usize) -> Result<Tensor, ModelError> {
        let mut g = self.prefill_staging.lock().map_err(|_| zerr("буфер префилла отравлен"))?;
        if g.as_ref().is_none_or(|b| b.numel() < bytes) {
            *g = Some(Tensor::empty_uninit(vec![bytes], DType::U8, self.device).map_err(zerr)?);
        }
        Ok(g.as_ref().unwrap().clone())
    }

    /// Порог слотов на слой, ниже которого слой не собирается (по умолчанию
    /// 64: при меньшем числе часы вытесняют почти на каждом шаге).
    pub fn set_min_slots(&self, n: usize) {
        self.min_slots.store(n.max(1), std::sync::atomic::Ordering::Relaxed);
    }

    pub fn min_slots(&self) -> usize {
        self.min_slots.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn slots_per_layer(&self) -> usize {
        self.slots_per_layer.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Назначить размер (до сборки слоёв; 0 — сбросить перед перестройкой).
    pub fn set_slots_per_layer(&self, n: usize) {
        self.slots_per_layer.store(n, std::sync::atomic::Ordering::Relaxed);
    }

    /// Индексы `start..start+len` (U32, на карте), из кэша.
    pub fn iota_range(&self, start: usize, len: usize) -> Result<Tensor, ModelError> {
        static RANGES: std::sync::OnceLock<Mutex<std::collections::HashMap<(usize, usize, usize), Tensor>>> = std::sync::OnceLock::new();
        let key = (self as *const Self as usize, start, len);
        let mut g = RANGES.get_or_init(|| Mutex::new(Default::default())).lock().map_err(|_| zerr("индексы отравлены"))?;
        if let Some(t) = g.get(&key) {
            return Ok(t.clone());
        }
        if synaptix_core::device::cuda::graph_capturing() {
            return Err(zerr("аллокация индексов iota_range под захватом CUDA-графа запрещена"));
        }
        let t = Tensor::from_vec::<_, u32>((start as u32..(start + len) as u32).collect(), vec![len], self.device).map_err(zerr)?;
        g.insert(key, t.clone());
        Ok(t)
    }

    fn iota(&self, pairs: usize) -> Result<Tensor, ModelError> {
        let mut g = self.iota.lock().map_err(|_| zerr("индексы отравлены"))?;
        if g.len() <= pairs {
            g.resize(pairs + 1, None);
        }
        if let Some(t) = &g[pairs] {
            return Ok(t.clone());
        }
        if synaptix_core::device::cuda::graph_capturing() {
            return Err(zerr("аллокация индексов iota под захватом CUDA-графа запрещена"));
        }
        let t = Tensor::from_vec::<_, u32>((0..pairs as u32).collect(), vec![pairs], self.device).map_err(zerr)?;
        g[pairs] = Some(t.clone());
        Ok(t)
    }
}

impl synaptix_core::memory::reclaim::Reclaimable for ZcPool {
    fn reclaim(&self, device: Device, want: usize) -> usize {
        if want == 0 || device != self.device || synaptix_core::device::cuda::graph_capturing() {
            return 0;
        }
        self.try_release_all()
    }

    fn reclaimable_bytes(&self, device: Device) -> usize {
        if device != self.device {
            return 0;
        }
        self.held_bytes()
    }
}

/// Состояние слоя — всё на карте.
pub struct ZcLayer {
    tab_gu: Tensor,
    tab_dn: Tensor,
    host_gu: Tensor,
    host_dn: Tensor,
    /// Адреса масштабов в RAM (только NVFP4/MXFP8).
    host_s: Option<(Tensor, Tensor)>,
    owner: Tensor,
    used: Tensor,
    clock: Tensor,
    stats: Tensor,
    _slots: Tensor,
    slot_base: u64,
    gu_shape: (usize, usize),
    dn_shape: (usize, usize),
    dtype: DType,
    gu_bytes: usize,
    dn_bytes: usize,
    /// Масштабы gate_up / down (0 — одноблобный формат).
    gu_s_bytes: usize,
    dn_s_bytes: usize,
    /// Перемешанная раскладка NVFP4 (Blackwell FP4 Tensor Core `gemv_indexed`).
    shuffled: bool,
    experts: usize,
    n_slots: usize,
    /// Частоты выбора на префилле — затравка следующей сборки.
    seed: Vec<f32>,
    /// Адреса блобов всех экспертов в закреплённой RAM (для асинхронной DMA-подкачки на префилле).
    host_blobs: Vec<ExpertBlobs>,
    ord: usize,
    pf: Mutex<Option<PfScratch>>,
    pending: Mutex<Option<(LoaderDone, Tensor)>>,
    dec: Mutex<Option<Arc<DecodeScratch>>>,
}

pub struct DecodeScratch {
    pub idx: Tensor,
    pub wts: Tensor,
    pub logits: Tensor,
    pub eff_gu: Tensor,
    pub eff_dn: Tensor,
    pub eff_s: Option<(Tensor, Tensor)>,
    pub cp: Tensor,
    pub gu_t: ExpertTable,
    pub dn_t: ExpertTable,
    pub iota: Tensor,
    pub sync: synaptix_core::device::cuda::StreamSyncPair,
    pub k: usize,
}

struct PfScratch {
    logits: Tensor,
    idx: Tensor,
    wts: Tensor,
    cp: Tensor,
    eff: Tensor,
    rows: usize,
    k: usize,
}

impl Drop for ZcLayer {
    fn drop(&mut self) {
        // Ядра второго стрима могут ещё читать слоты и скретч.
        if self.pending.lock().map(|p| p.is_some()).unwrap_or(true) {
            let _ = synaptix_core::device::cuda::synchronize_all(self.ord);
        }
    }
}

impl ZcLayer {
    /// Собрать слой: самые частые на префилле эксперты — сразу в слоты (DMA
    /// в loader-стриме, default ждёт событие — хост нет), остальные — в RAM.
    /// `None` — зеркало не покрывает какого-то эксперта, размер пула не
    /// назначен или слотов слишком мало.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        source: &dyn ExpertSource,
        layer: usize,
        experts: usize,
        dtype: DType,
        gu_shape: (usize, usize),
        dn_shape: (usize, usize),
        pool: &ZcPool,
        seed_counts: Option<&[f32]>,
    ) -> Result<Option<Self>, ModelError> {
        if !matches!(pool.device, Device::Cuda(_)) || pool.slots_per_layer().min(experts) < pool.min_slots.load(std::sync::atomic::Ordering::Relaxed) {
            return Ok(None);
        }
        // Для NVFP4 на Blackwell предпочитаем перемешанное зеркало (FP4 Tensor
        // Core `gemv_indexed` + нулевая переупаковка на префилле); иначе натуральное.
        let mut shuffled = false;
        let mut blobs = Vec::with_capacity(experts);
        if dtype == DType::NVFP4 && source.blob_addrs4_shuf(layer, 0).is_some() {
            let mut ok_all = true;
            for e in 0..experts {
                match source.blob_addrs4_shuf(layer, e) {
                    Some(b) => blobs.push(b),
                    None => {
                        ok_all = false;
                        break;
                    }
                }
            }
            if ok_all {
                shuffled = true;
            } else {
                blobs.clear();
            }
        }
        if !shuffled {
            for e in 0..experts {
                match source.blob_addrs4(layer, e) {
                    Some(b) => blobs.push(b),
                    None => return Ok(None),
                }
            }
        }
        Self::build_from_blobs_with(&blobs, dtype, gu_shape, dn_shape, pool, seed_counts, shuffled)
    }

    /// Собрать слой по готовым адресам экспертов в закреплённой RAM — для
    /// модели без [`ExpertSource`]. `gu_shape`/`dn_shape` — `(N, K)` матриц
    /// gate_up и down; формат — [`zc_format`]. Самые частые по `seed_counts`
    /// эксперты сразу копируются в слоты. `None` — формат/размеры не годятся
    /// (блобы не кратны 16, адрес не выровнен, нет адреса масштабов у
    /// NVFP4/MXFP8), размер пула не назначен или слотов меньше порога пула.
    pub fn build_from_blobs(
        blobs: &[ExpertBlobs],
        dtype: DType,
        gu_shape: (usize, usize),
        dn_shape: (usize, usize),
        pool: &ZcPool,
        seed_counts: Option<&[f32]>,
    ) -> Result<Option<Self>, ModelError> {
        Self::build_from_blobs_with(blobs, dtype, gu_shape, dn_shape, pool, seed_counts, false)
    }

    fn build_from_blobs_with(
        blobs: &[ExpertBlobs],
        dtype: DType,
        gu_shape: (usize, usize),
        dn_shape: (usize, usize),
        pool: &ZcPool,
        seed_counts: Option<&[f32]>,
        shuffled: bool,
    ) -> Result<Option<Self>, ModelError> {
        let Device::Cuda(ord) = pool.device else { return Ok(None) };
        let experts = blobs.len();
        let n_slots = pool.slots_per_layer().min(experts);
        if experts == 0 || n_slots < pool.min_slots.load(std::sync::atomic::Ordering::Relaxed).min(experts) || !zc_format(dtype) {
            return Ok(None);
        }
        let sizes = |shape: (usize, usize)| synaptix_core::quant::matrix_blob_bytes(dtype, shape.0, shape.1);
        let (Some((gu_bytes, gu_s_bytes)), Some((dn_bytes, dn_s_bytes))) = (sizes(gu_shape), sizes(dn_shape)) else { return Ok(None) };
        if (gu_bytes | dn_bytes | gu_s_bytes | dn_s_bytes) % 16 != 0 || gu_bytes == 0 || dn_bytes == 0 {
            return Ok(None);
        }
        let split = gu_s_bytes > 0;
        if split != (dn_s_bytes > 0) {
            return Ok(None);
        }
        let ok = |a: u64| a != 0 && a % 16 == 0;
        if !blobs.iter().all(|b| ok(b.gu) && ok(b.dn) && (!split || (ok(b.gu_s) && ok(b.dn_s)))) {
            return Ok(None);
        }
        let slot_bytes = gu_bytes + gu_s_bytes + dn_bytes + dn_s_bytes;
        let dn_off = gu_bytes + gu_s_bytes;
        let slots = Tensor::zeros(vec![n_slots * slot_bytes], DType::U8, pool.device).map_err(zerr)?;
        let slot_base = addr(&slots)?;
        // Затравка: частые — в слоты.
        let seed = seed_counts.filter(|c| c.len() == experts).map(|c| c.to_vec()).unwrap_or_else(|| vec![0.0; experts]);
        let mut order: Vec<usize> = (0..experts).collect();
        order.sort_by(|a, b| seed[*b].total_cmp(&seed[*a]));
        let mut tab_gu: Vec<i64> = blobs.iter().map(|a| (a.gu | 1) as i64).collect();
        let mut tab_dn: Vec<i64> = blobs.iter().map(|a| (a.dn | 1) as i64).collect();
        let mut owner = vec![-1i32; n_slots];
        let mut copies = 0usize;
        // Буфер слотов выделен и обнулён в default-стриме: копии loader-стрима
        // обязаны идти после этого, иначе обнуление сотрёт затравку (гонка
        // проявлялась только на занятой карте).
        synaptix_core::device::cuda::loader_wait_default(ord).map_err(zerr)?;
        for (s, e) in order.into_iter().take(n_slots).enumerate() {
            if seed[e] <= 0.0 {
                break;
            }
            let dst = slot_base + (s * slot_bytes) as u64;
            let b = &blobs[e];
            let cp = |off: usize, src: u64, len: usize| synaptix_core::device::cuda::loader_copy_from_pinned(ord, dst + off as u64, src, len).map_err(zerr);
            cp(0, b.gu, gu_bytes)?;
            cp(dn_off, b.dn, dn_bytes)?;
            if split {
                cp(gu_bytes, b.gu_s, gu_s_bytes)?;
                cp(dn_off + dn_bytes, b.dn_s, dn_s_bytes)?;
            }
            tab_gu[e] = dst as i64;
            tab_dn[e] = (dst + dn_off as u64) as i64;
            owner[s] = e as i32;
            copies += 1;
        }
        if copies > 0 {
            LoaderDone::record(ord).and_then(|d| d.wait_default()).map_err(zerr)?;
        }
        let dev = pool.device;
        let t_i64 = |v: Vec<i64>| Tensor::from_vec::<_, i64>(v, vec![experts], dev).map_err(zerr);
        let host_s = if split {
            Some((t_i64(blobs.iter().map(|a| a.gu_s as i64).collect())?, t_i64(blobs.iter().map(|a| a.dn_s as i64).collect())?))
        } else {
            None
        };
        let me = Self {
            tab_gu: t_i64(tab_gu)?,
            tab_dn: t_i64(tab_dn)?,
            host_gu: t_i64(blobs.iter().map(|a| a.gu as i64).collect())?,
            host_dn: t_i64(blobs.iter().map(|a| a.dn as i64).collect())?,
            host_s,
            owner: Tensor::from_vec::<_, i32>(owner, vec![n_slots], dev).map_err(zerr)?,
            used: Tensor::zeros(vec![n_slots], DType::U8, dev).map_err(zerr)?,
            clock: Tensor::zeros(vec![1], DType::U32, dev).map_err(zerr)?,
            stats: Tensor::zeros(vec![4], DType::U32, dev).map_err(zerr)?,
            _slots: slots,
            slot_base,
            gu_shape,
            dn_shape,
            dtype,
            gu_bytes,
            dn_bytes,
            gu_s_bytes,
            dn_s_bytes,
            shuffled,
            experts,
            n_slots,
            seed,
            host_blobs: blobs.to_vec(),
            ord,
            pf: Mutex::new(None),
            pending: Mutex::new(None),
            dec: Mutex::new(None),
        };
        Ok(Some(me))
    }

    /// Общая часть аргументов ядер: таблицы, слоты, размеры.
    fn launch_base(&self) -> Result<ZcLaunch, ModelError> {
        let (hgs, hds) = match &self.host_s {
            Some((g, d)) => (addr(g)?, addr(d)?),
            None => (0, 0),
        };
        Ok(ZcLaunch {
            tab_gu: addr(&self.tab_gu)?,
            tab_dn: addr(&self.tab_dn)?,
            host_gu: addr(&self.host_gu)?,
            host_dn: addr(&self.host_dn)?,
            owner: addr(&self.owner)?,
            used: addr(&self.used)?,
            clock: addr(&self.clock)?,
            stats: addr(&self.stats)?,
            slot_base: self.slot_base,
            slot_bytes: self.slot_bytes() as u64,
            gu_bytes: self.gu_bytes as u64,
            dn_bytes: self.dn_bytes as u64,
            experts: self.experts as u32,
            slots: self.n_slots as u32,
            host_gu_s: hgs,
            host_dn_s: hds,
            gu_s_bytes: self.gu_s_bytes as u64,
            dn_s_bytes: self.dn_s_bytes as u64,
            ..Default::default()
        })
    }

    /// Масштабы отдельным блобом (NVFP4, MXFP8).
    pub fn split_scales(&self) -> bool {
        self.host_s.is_some()
    }

    /// Перемешанная раскладка NVFP4 (Blackwell FP4 Tensor Core `gemv_indexed`).
    pub fn is_shuffled(&self) -> bool {
        self.shuffled
    }

    /// Байт на слот (packed и масштабы обеих матриц).
    pub fn slot_bytes(&self) -> usize {
        self.gu_bytes + self.gu_s_bytes + self.dn_bytes + self.dn_s_bytes
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn experts(&self) -> usize {
        self.experts
    }

    /// Частоты префилла — затравка следующей сборки.
    pub fn counts(&self) -> &[f32] {
        &self.seed
    }

    /// Таблицы по парам шага: кэш на карте обновлён, промахи скопированы в
    /// свои новые слоты.
    pub fn stage(&self, pool: &ZcPool, idx: &Tensor) -> Result<(ExpertTable, ExpertTable, Tensor), ModelError> {
        self.stage_routed(pool, idx, None)
    }

    /// Как [`Self::stage`], но выбор экспертов считается тут же на карте:
    /// `route = (вес роутера f32 [E, H], x f16/bf16 [rows, H], wts f32 [rows·k])` —
    /// `idx` и `wts` заполняются ядрами (роутер → top-k → softmax).
    pub fn stage_routed(
        &self,
        pool: &ZcPool,
        idx: &Tensor,
        route: Option<(&Tensor, &Tensor, &Tensor)>,
    ) -> Result<(ExpertTable, ExpertTable, Tensor), ModelError> {
        self.stage_routed_impl(pool, idx, route, None)
    }

    /// То же, но для sigmoid-роутера (Hy4): `sigmoid(W·x) + select_bias` → top-k →
    /// нормировка чистых `sigmoid` × `routed_scale`.
    pub fn stage_routed_sigmoid(
        &self,
        pool: &ZcPool,
        idx: &Tensor,
        router: &Tensor,
        x: &Tensor,
        wts: &Tensor,
        select_bias: Option<&Tensor>,
        routed_scale: f32,
    ) -> Result<(ExpertTable, ExpertTable, Tensor), ModelError> {
        self.stage_routed_impl(pool, idx, Some((router, x, wts)), Some((select_bias, routed_scale)))
    }

    fn stage_routed_impl(
        &self,
        pool: &ZcPool,
        idx: &Tensor,
        route: Option<(&Tensor, &Tensor, &Tensor)>,
        sigmoid: Option<(Option<&Tensor>, f32)>,
    ) -> Result<(ExpertTable, ExpertTable, Tensor), ModelError> {
        self.resolve_pending()?;
        let pairs = idx.numel();
        let dev = pool.device;
        let split = self.split_scales();
        let eff_gu = Tensor::empty_uninit(vec![pairs], DType::I64, dev).map_err(zerr)?;
        let eff_dn = Tensor::empty_uninit(vec![pairs], DType::I64, dev).map_err(zerr)?;
        // Масштабы — отдельными тензорами: таблица GEMV берёт хранилище целиком.
        let eff_s = if split {
            Some((
                Tensor::empty_uninit(vec![pairs], DType::I64, dev).map_err(zerr)?,
                Tensor::empty_uninit(vec![pairs], DType::I64, dev).map_err(zerr)?,
            ))
        } else {
            None
        };
        let cp = Tensor::empty_uninit(vec![if split { 5 } else { 3 }, pairs], DType::I64, dev).map_err(zerr)?;
        let cpa = addr(&cp)?;
        let row = 8 * pairs as u64;
        let mut a = self.launch_base()?;
        a.idx = addr(idx)?;
        a.eff_gu = addr(&eff_gu)?;
        a.eff_dn = addr(&eff_dn)?;
        a.cp_src_gu = cpa;
        a.cp_src_dn = cpa + row;
        a.cp_dst = cpa + 2 * row;
        a.pairs = pairs as u32;
        if let Some((g, d)) = &eff_s {
            a.eff_gu_s = addr(g)?;
            a.eff_dn_s = addr(d)?;
            a.cp_src_gu_s = cpa + 3 * row;
            a.cp_src_dn_s = cpa + 4 * row;
        }
        let mut _logits = None;
        if let Some((router, x, wts)) = route {
            let rows = x.dims()[0];
            let h = x.dims()[1];
            let lg = Tensor::empty_uninit(vec![rows, self.experts], DType::F32, dev).map_err(zerr)?;
            a.router_w = addr(router)?;
            a.x = addr(x)?;
            a.logits = addr(&lg)?;
            a.wts = addr(wts)?;
            a.rows = rows as u32;
            a.k = (pairs / rows.max(1)) as u32;
            a.h = h as u32;
            if x.dtype() == DType::BF16 {
                a._pad |= 2;
            }
            if let Some((bias, scale)) = sigmoid {
                a._pad |= 4;
                a.select_bias = match bias {
                    Some(b) => addr(b)?,
                    None => 0,
                };
                a.routed_scale = scale;
            }
            _logits = Some(lg);
        }
        synaptix_core::tensor::ops::moe_zc_lru(dev, &a).map_err(zerr)?;
        drop(cp);
        let (gu, dn) = match eff_s {
            Some((gs, ds)) if self.shuffled => (
                ExpertTable::from_tensors_nvfp4(self.gu_shape.0, self.gu_shape.1, eff_gu, gs),
                ExpertTable::from_tensors_nvfp4(self.dn_shape.0, self.dn_shape.1, eff_dn, ds),
            ),
            Some((gs, ds)) => (
                ExpertTable::from_tensors_dense(self.gu_shape.0, self.gu_shape.1, self.dtype, eff_gu, gs),
                ExpertTable::from_tensors_dense(self.dn_shape.0, self.dn_shape.1, self.dtype, eff_dn, ds),
            ),
            None => (
                ExpertTable::from_tensor_dense(self.gu_shape.0, self.gu_shape.1, self.dtype, eff_gu),
                ExpertTable::from_tensor_dense(self.dn_shape.0, self.dn_shape.1, self.dtype, eff_dn),
            ),
        };
        let gu = gu.ok_or_else(|| zerr("таблица gate_up"))?;
        let dn = dn.ok_or_else(|| zerr("таблица down"))?;
        Ok((gu, dn, pool.iota(pairs)?))
    }

    pub fn has_decode_scratch(&self, k: usize) -> bool {
        self.dec.lock().ok().and_then(|g| g.as_ref().map(|s| s.k == k)).unwrap_or(false)
    }

    pub fn ensure_decode_scratch(&self, pool: &ZcPool, k: usize) -> Result<Arc<DecodeScratch>, ModelError> {
        let mut g = self.dec.lock().map_err(|_| zerr("скретч декода отравлен"))?;
        if let Some(sc) = g.as_ref().filter(|s| s.k == k) {
            return Ok(sc.clone());
        }
        if synaptix_core::device::cuda::graph_capturing() {
            return Err(zerr("аллокация DecodeScratch под захватом CUDA-графа запрещена"));
        }
        let dev = pool.device;
        let split = self.split_scales();
        let idx = Tensor::zeros(vec![k], DType::U32, dev).map_err(zerr)?;
        let wts = Tensor::zeros(vec![k], DType::F32, dev).map_err(zerr)?;
        let logits = Tensor::zeros(vec![1, self.experts], DType::F32, dev).map_err(zerr)?;
        let eff_gu = Tensor::zeros(vec![k], DType::I64, dev).map_err(zerr)?;
        let eff_dn = Tensor::zeros(vec![k], DType::I64, dev).map_err(zerr)?;
        let eff_s = if split {
            Some((
                Tensor::zeros(vec![k], DType::I64, dev).map_err(zerr)?,
                Tensor::zeros(vec![k], DType::I64, dev).map_err(zerr)?,
            ))
        } else {
            None
        };
        let cp = Tensor::zeros(vec![if split { 5 } else { 3 }, k], DType::I64, dev).map_err(zerr)?;
        let (gu_t, dn_t) = match &eff_s {
            Some((gs, ds)) if self.shuffled => (
                ExpertTable::from_tensors_nvfp4(self.gu_shape.0, self.gu_shape.1, eff_gu.clone(), gs.clone()),
                ExpertTable::from_tensors_nvfp4(self.dn_shape.0, self.dn_shape.1, eff_dn.clone(), ds.clone()),
            ),
            Some((gs, ds)) => (
                ExpertTable::from_tensors_dense(self.gu_shape.0, self.gu_shape.1, self.dtype, eff_gu.clone(), gs.clone()),
                ExpertTable::from_tensors_dense(self.dn_shape.0, self.dn_shape.1, self.dtype, eff_dn.clone(), ds.clone()),
            ),
            None => (
                ExpertTable::from_tensor_dense(self.gu_shape.0, self.gu_shape.1, self.dtype, eff_gu.clone()),
                ExpertTable::from_tensor_dense(self.dn_shape.0, self.dn_shape.1, self.dtype, eff_dn.clone()),
            ),
        };
        let gu_t = gu_t.ok_or_else(|| zerr("таблица gate_up"))?;
        let dn_t = dn_t.ok_or_else(|| zerr("таблица down"))?;
        let iota = pool.iota(k)?;
        let sync = synaptix_core::device::cuda::StreamSyncPair::new(self.ord).map_err(zerr)?;
        let sc = Arc::new(DecodeScratch { idx, wts, logits, eff_gu, eff_dn, eff_s, cp, gu_t, dn_t, iota, sync, k });
        *g = Some(sc.clone());
        Ok(sc)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn stage_routed_sigmoid_async(
        &self,
        pool: &ZcPool,
        k: usize,
        router: &Tensor,
        x: &Tensor,
        select_bias: Option<&Tensor>,
        routed_scale: f32,
    ) -> Result<Arc<DecodeScratch>, ModelError> {
        self.resolve_pending()?;
        let sc = self.ensure_decode_scratch(pool, k)?;
        let dev = pool.device;
        let cpa = addr(&sc.cp)?;
        let row = 8 * k as u64;
        let mut a = self.launch_base()?;
        a.idx = addr(&sc.idx)?;
        a.eff_gu = addr(&sc.eff_gu)?;
        a.eff_dn = addr(&sc.eff_dn)?;
        a.cp_src_gu = cpa;
        a.cp_src_dn = cpa + row;
        a.cp_dst = cpa + 2 * row;
        a.pairs = k as u32;
        if let Some((gs, ds)) = &sc.eff_s {
            a.eff_gu_s = addr(gs)?;
            a.eff_dn_s = addr(ds)?;
            a.cp_src_gu_s = cpa + 3 * row;
            a.cp_src_dn_s = cpa + 4 * row;
        }
        a.router_w = addr(router)?;
        a.x = addr(x)?;
        a.logits = addr(&sc.logits)?;
        a.wts = addr(&sc.wts)?;
        a.rows = 1;
        a.k = k as u32;
        a.h = x.dims()[1] as u32;
        a._pad = 4 | 16 | if x.dtype() == DType::BF16 { 2 } else { 0 };
        a.select_bias = match select_bias {
            Some(b) => addr(b)?,
            None => 0,
        };
        a.routed_scale = routed_scale;
        synaptix_core::tensor::ops::moe_zc_lru(dev, &a).map_err(zerr)?;
        sc.sync.fork_default_to_loader().map_err(zerr)?;
        a._pad = 8;
        a.router_w = 0;
        synaptix_core::tensor::ops::moe_zc_lru(dev, &a).map_err(zerr)?;
        Ok(sc)
    }

    /// Дождаться (на карте, не на хосте) упреждающей подкачки этого слоя:
    /// default-стрим ждёт событие второго стрима.
    fn resolve_pending(&self) -> Result<(), ModelError> {
        let p = self.pending.lock().map_err(|_| zerr("состояние отравлено"))?.take();
        if let Some((done, _x)) = p {
            done.wait_default().map_err(zerr)?;
            // `_x` освобождается здесь — после ожидания в порядке default-стрима.
        }
        Ok(())
    }

    /// Упреждающая подкачка: по входу MoE предыдущего слоя `x` (f16 [rows, H])
    /// роутер ЭТОГО слоя предсказывает top-`kpf`; до `budget` промахов
    /// поднимаются в слоты вторым стримом, пока default считает предыдущий
    /// слой. Шаг слоя дождётся события ([`Self::resolve_pending`]).
    pub fn prefetch(&self, pool: &ZcPool, router: &Tensor, x: &Tensor, kpf: usize, budget: usize) -> Result<(), ModelError> {
        if self.pending.lock().map(|p| p.is_some()).unwrap_or(true) {
            return Ok(());
        }
        let rows = x.dims()[0];
        let h = x.dims()[1];
        let dev = pool.device;
        let mut pf = self.pf.lock().map_err(|_| zerr("скретч отравлен"))?;
        if pf.as_ref().is_none_or(|s| s.rows < rows || s.k != kpf) {
            let r = rows.max(4);
            *pf = Some(PfScratch {
                logits: Tensor::zeros(vec![r, self.experts], DType::F32, dev).map_err(zerr)?,
                idx: Tensor::zeros(vec![r * kpf], DType::U32, dev).map_err(zerr)?,
                wts: Tensor::zeros(vec![r * kpf], DType::F32, dev).map_err(zerr)?,
                cp: Tensor::zeros(vec![if self.split_scales() { 5 } else { 3 }, r * kpf], DType::I64, dev).map_err(zerr)?,
                eff: Tensor::zeros(vec![if self.split_scales() { 4 } else { 2 }, r * kpf], DType::I64, dev).map_err(zerr)?,
                rows: r,
                k: kpf,
            });
        }
        let sc = pf.as_ref().expect("создан выше");
        let pairs = rows * kpf;
        let cpa = addr(&sc.cp)?;
        let cap = (sc.rows * kpf) as u64;
        let mut a = self.launch_base()?;
        a.idx = addr(&sc.idx)?;
        a.eff_gu = addr(&sc.eff)?;
        a.eff_dn = addr(&sc.eff)? + 8 * cap;
        a.cp_src_gu = cpa;
        a.cp_src_dn = cpa + 8 * cap;
        a.cp_dst = cpa + 16 * cap;
        a.pairs = pairs as u32;
        a._pad = 1 | if x.dtype() == DType::BF16 { 2 } else { 0 };
        a.router_w = addr(router)?;
        a.x = addr(x)?;
        a.logits = addr(&sc.logits)?;
        a.wts = addr(&sc.wts)?;
        a.rows = rows as u32;
        a.k = kpf as u32;
        a.h = h as u32;
        a._pad2 = budget as u32;
        if self.split_scales() {
            // Таблицы eff в упреждении не пишутся, но адреса — в свой скретч.
            a.eff_gu_s = addr(&sc.eff)? + 16 * cap;
            a.eff_dn_s = addr(&sc.eff)? + 24 * cap;
            a.cp_src_gu_s = cpa + 24 * cap;
            a.cp_src_dn_s = cpa + 32 * cap;
        }
        // Второй стрим стартует после всего, что уже поставлено в default
        // (вход `x`, прошлые шаги слоя), и считает параллельно дальнейшему.
        synaptix_core::device::cuda::loader_wait_default(self.ord).map_err(zerr)?;
        synaptix_core::tensor::ops::moe_zc_lru(dev, &a).map_err(zerr)?;
        let done = LoaderDone::record(self.ord).map_err(zerr)?;
        *self.pending.lock().map_err(|_| zerr("состояние отравлено"))? = Some((done, x.clone()));
        Ok(())
    }

    /// (попадания, выборы) — синхронное чтение счётчиков, только для логов.
    pub fn stats(&self) -> (u64, u64) {
        self.stats
            .to_device(Device::Cpu)
            .and_then(|t| t.to_vec1::<u32>())
            .map(|v| (v[0] as u64, v[1] as u64))
            .unwrap_or((0, 0))
    }

    pub fn slots(&self) -> usize {
        self.n_slots
    }

    pub fn device_bytes(&self) -> usize {
        let tables = self.experts * (8 * 4 + if self.host_s.is_some() { 8 * 2 } else { 0 })
            + self.n_slots * 5
            + 20;
        self._slots.numel() + tables
    }

    pub fn host_blobs(&self) -> &[ExpertBlobs] {
        &self.host_blobs
    }

    pub fn slot_base(&self) -> u64 {
        self.slot_base
    }

    pub fn gu_bytes(&self) -> usize {
        self.gu_bytes
    }

    pub fn gu_s_bytes(&self) -> usize {
        self.gu_s_bytes
    }

    pub fn dn_bytes(&self) -> usize {
        self.dn_bytes
    }

    pub fn dn_s_bytes(&self) -> usize {
        self.dn_s_bytes
    }

    pub fn gu_shape(&self) -> (usize, usize) {
        self.gu_shape
    }

    pub fn dn_shape(&self) -> (usize, usize) {
        self.dn_shape
    }

    pub fn ord(&self) -> usize {
        self.ord
    }

    pub fn slot_owners(&self) -> Result<Vec<i32>, ModelError> {
        self.owner.to_device(Device::Cpu).and_then(|t| t.to_vec1::<i32>()).map_err(zerr)
    }

    pub fn prefill_pipelined<F>(
        &self,
        pool: &ZcPool,
        segs: &[(u32, usize, usize)],
        rows_all: &[u32],
        mut on_group: F,
    ) -> Result<(), ModelError>
    where
        F: FnMut(&[(u32, usize, usize)], &ExpertTable, &ExpertTable, &Tensor, &[(u32, u32, u32)]) -> Result<(), ModelError>,
    {
        if segs.is_empty() {
            return Ok(());
        }
        self.resolve_pending()?;
        let dev = pool.device;
        let ord = self.ord;
        let split = self.split_scales();
        let gu_b = self.gu_bytes;
        let gu_sb = self.gu_s_bytes;
        let dn_b = self.dn_bytes;
        let dn_sb = self.dn_s_bytes;
        let dn_off = gu_b + gu_sb;
        let slot_b = dn_off + dn_b + dn_sb;
        let slot_base = self.slot_base;

        let owners = self.slot_owners()?;
        let mut slot_of = vec![-1i32; self.experts];
        for (s, &o) in owners.iter().enumerate() {
            if o >= 0 && (o as usize) < self.experts {
                slot_of[o as usize] = s as i32;
            }
        }

        let mut hits: Vec<(u32, usize, usize)> = Vec::new();
        let mut misses: Vec<(u32, usize, usize)> = Vec::new();
        for &s in segs {
            if slot_of[s.0 as usize] >= 0 {
                hits.push(s);
            } else {
                misses.push(s);
            }
        }

        let make_table = |addrs: &[i64], s_addrs: &[i64], shape: (usize, usize)| -> Result<ExpertTable, ModelError> {
            let a = Tensor::from_vec::<_, i64>(addrs.to_vec(), vec![addrs.len()], dev).map_err(zerr)?;
            let tbl = if split {
                let sa = Tensor::from_vec::<_, i64>(s_addrs.to_vec(), vec![s_addrs.len()], dev).map_err(zerr)?;
                if self.shuffled {
                    ExpertTable::from_tensors_nvfp4(shape.0, shape.1, a, sa)
                } else {
                    ExpertTable::from_tensors_dense(shape.0, shape.1, self.dtype, a, sa)
                }
            } else {
                ExpertTable::from_tensor_dense(shape.0, shape.1, self.dtype, a)
            };
            tbl.ok_or_else(|| zerr("таблица prefill_pipelined"))
        };

        let mut run_group = |g: &[(u32, usize, usize)], bases: &[u64]| -> Result<(), ModelError> {
            let mut gu_a = Vec::with_capacity(g.len());
            let mut gu_sa = Vec::with_capacity(if split { g.len() } else { 0 });
            let mut dn_a = Vec::with_capacity(g.len());
            let mut dn_sa = Vec::with_capacity(if split { g.len() } else { 0 });
            let total_rows: usize = g.iter().map(|s| s.2 - s.1).sum();
            let mut group_rows = Vec::with_capacity(total_rows);
            let mut rel_segs = Vec::with_capacity(g.len());
            let mut cur = 0u32;
            for (u, (&s, &b)) in g.iter().zip(bases.iter()).enumerate() {
                gu_a.push(b as i64);
                dn_a.push((b + dn_off as u64) as i64);
                if split {
                    gu_sa.push((b + gu_b as u64) as i64);
                    dn_sa.push((b + (dn_off + dn_b) as u64) as i64);
                }
                let len = (s.2 - s.1) as u32;
                group_rows.extend_from_slice(&rows_all[s.1..s.2]);
                rel_segs.push((u as u32, cur, cur + len));
                cur += len;
            }
            let gu_t = make_table(&gu_a, &gu_sa, self.gu_shape)?;
            let dn_t = make_table(&dn_a, &dn_sa, self.dn_shape)?;
            let row_idx = Tensor::from_vec::<_, u32>(group_rows, vec![total_rows], dev).map_err(zerr)?;
            on_group(g, &gu_t, &dn_t, &row_idx, &rel_segs)
        };

        if misses.is_empty() {
            for g in hits.chunks(32) {
                let bases: Vec<u64> = g.iter().map(|s| slot_base + (slot_of[s.0 as usize] as usize * slot_b) as u64).collect();
                run_group(g, &bases)?;
            }
            return Ok(());
        }

        const BATCH: usize = 16;
        let staging = pool.prefill_staging(2 * BATCH * slot_b)?;
        let stg_base = addr(&staging)?;
        let half_bytes = (BATCH * slot_b) as u64;
        let blobs = &self.host_blobs;

        let copy_batch = |batch: &[(u32, usize, usize)], buf_idx: usize| -> Result<LoaderDone, ModelError> {
            let base = stg_base + (buf_idx as u64) * half_bytes;
            for (j, s) in batch.iter().enumerate() {
                let b = &blobs[s.0 as usize];
                let dst = base + (j * slot_b) as u64;
                synaptix_core::device::cuda::loader_copy_from_pinned(ord, dst, b.gu, gu_b).map_err(zerr)?;
                synaptix_core::device::cuda::loader_copy_from_pinned(ord, dst + dn_off as u64, b.dn, dn_b).map_err(zerr)?;
                if split {
                    synaptix_core::device::cuda::loader_copy_from_pinned(ord, dst + gu_b as u64, b.gu_s, gu_sb).map_err(zerr)?;
                    synaptix_core::device::cuda::loader_copy_from_pinned(ord, dst + (dn_off + dn_b) as u64, b.dn_s, dn_sb).map_err(zerr)?;
                }
            }
            LoaderDone::record(ord).map_err(zerr)
        };

        let batches: Vec<&[(u32, usize, usize)]> = misses.chunks(BATCH).collect();
        synaptix_core::device::cuda::loader_wait_default(ord).map_err(zerr)?;
        let mut pending = Some((copy_batch(batches[0], 0)?, 0usize));

        for g in hits.chunks(32) {
            let bases: Vec<u64> = g.iter().map(|s| slot_base + (slot_of[s.0 as usize] as usize * slot_b) as u64).collect();
            run_group(g, &bases)?;
        }

        for bi in 0..batches.len() {
            let (done, buf_idx) = pending.take().expect("batch pending");
            done.wait_default().map_err(zerr)?;
            let next_bi = bi + 1;
            let next_buf = 1 - buf_idx;
            if next_bi < batches.len() {
                if bi >= 1 {
                    synaptix_core::device::cuda::loader_wait_default(ord).map_err(zerr)?;
                }
                pending = Some((copy_batch(batches[next_bi], next_buf)?, next_buf));
            }
            let base = stg_base + (buf_idx as u64) * half_bytes;
            let bases: Vec<u64> = (0..batches[bi].len()).map(|j| base + (j * slot_b) as u64).collect();
            run_group(batches[bi], &bases)?;
        }
        Ok(())
    }
}
