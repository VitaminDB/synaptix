//! Асинхронный zero-sync пул CPU для гибридного MoE (архитектура Basalt).
//!
//! GPU-ядро `zc_lru_hybrid` делит промахи кэша VRAM между PCIe (`zc_copy` + GPU GEMV)
//! и DDR5 (этот пул): записывает задание и вход `x` в mapped pinned-буфер
//! [`ZcCpuMailbox`] и публикует `req_seq` с системным барьером (`st.release.sys`).
//! Постоянные рабочие потоки CPU (spin-wait без `cudaStreamSynchronize` и без
//! аллокаций на шаге) считают NVFP4-экспертов прямо по перемешанному зеркалу RAM,
//! суммируют их взвешенный вклад в `y_out` и публикуют `done_seq`.
//! GPU-ядро `zc_cpu_wait_add` в том же CUDA-графе ждёт `done_seq` и прибавляет
//! `y_out` к результату GPU.
//!
//! Синхронизация фаз — по числу выполненных элементов (`items_done == total`)
//! в 8-слотовом кольце фаз: вытеснение любого рабочего потока планировщиком ОС
//! не тормозит шаг — остальные потоки разбирают оставшиеся чанки без ожидания.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use synaptix_core::memory::pinned::PinnedBuf;

use super::nvfp4dot::{gemv_shuf, ActQ};

/// Максимальное число строк батча декода (T ≤ 8).
pub const ZC_CPU_MAX_ROWS: usize = 8;
/// Максимальное число CPU-пар `(токен, эксперт)` за один слой.
pub const ZC_CPU_MAX_PAIRS: usize = 64;
/// Максимальная скрытая размерность `H` (Qwen3.8 = 3072).
pub const ZC_CPU_MAX_H: usize = 8192;
/// Максимальная промежуточная размерность `2 * inter` для скретча `gate_up`.
const ZC_CPU_MAX_GU_N: usize = 8192;

/// Общий mapped pinned-буфер GPU↔CPU.
///
/// Раскладка обязана байт в байт совпадать с `struct ZcCpuMailbox` в
/// `crates/synaptix-kernels-cuda/src/cu/fused/moe_zc_stage.cu`!
#[repr(C, align(64))]
pub struct ZcCpuMailbox {
    // ── Линия кэша 0 (пишет GPU с st.release.sys, читает CPU с Acquire) ────
    pub req_seq: AtomicU32,
    pub rows: u32,
    pub h: u32,
    pub inter: u32,
    pub n_pairs: u32,
    /// 0 = F16, 1 = BF16.
    pub x_dtype: u32,
    /// 0 = SiLU, 1 = SiLU с ограничением `act_clamp`.
    pub act_kind: u32,
    pub act_clamp: f32,
    pub gu_bytes: u32,
    pub gu_s_bytes: u32,
    pub dn_bytes: u32,
    pub dn_s_bytes: u32,
    pub _pad0: [u32; 4],

    // ── Линия кэша 1 (пишет CPU с Release, читает GPU с ld.acquire.sys) ────
    pub done_seq: AtomicU32,
    pub _pad1: [u32; 15],

    // ── Дескрипторы пар (выровнено на 64) ──────────────────────────────────
    pub gu_p: [u64; ZC_CPU_MAX_PAIRS],
    pub gu_s: [u64; ZC_CPU_MAX_PAIRS],
    pub dn_p: [u64; ZC_CPU_MAX_PAIRS],
    pub dn_s: [u64; ZC_CPU_MAX_PAIRS],
    pub tok_idx: [u32; ZC_CPU_MAX_PAIRS],
    pub weight: [f32; ZC_CPU_MAX_PAIRS],

    // ── Входные активации `x[rows, h]` (F16 или BF16 в сырых u16) ──────────
    pub x_in: [u16; ZC_CPU_MAX_ROWS * ZC_CPU_MAX_H],

    // ── Выходная взвешенная сумма `y_out[rows, h]` (F32) ───────────────────
    pub y_out: [f32; ZC_CPU_MAX_ROWS * ZC_CPU_MAX_H],
}

// Статическая проверка ключевых смещений (должна совпадать с CUDA-структурой).
const _: () = {
    assert!(std::mem::align_of::<ZcCpuMailbox>() == 64);
    assert!(std::mem::offset_of!(ZcCpuMailbox, req_seq) == 0);
    assert!(std::mem::offset_of!(ZcCpuMailbox, done_seq) == 64);
    assert!(std::mem::offset_of!(ZcCpuMailbox, gu_p) == 128);
};

#[inline(always)]
fn spin_pause() {
    #[cfg(target_arch = "x86_64")]
    std::arch::x86_64::_mm_pause();
    #[cfg(not(target_arch = "x86_64"))]
    std::hint::spin_loop();
}

#[inline(always)]
fn f16_bits_to_f32(bits: u16) -> f32 {
    half::f16::from_bits(bits).to_f32()
}

#[inline(always)]
fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline(always)]
fn silu_mul(g: f32, u: f32, act_kind: u32, clamp: f32) -> f32 {
    if act_kind == 1 {
        let gc = g.min(clamp);
        let uc = u.clamp(-clamp, clamp);
        (gc / (1.0 + (-gc).exp())) * uc
    } else {
        (g / (1.0 + (-g).exp())) * u
    }
}

const PHASE_SLOTS: usize = 8;

#[repr(align(64))]
struct PhaseSlot {
    epoch: AtomicU64,
    kind: AtomicU32,
    total: AtomicUsize,
    next: AtomicUsize,
    items_done: AtomicUsize,
}

impl PhaseSlot {
    fn new() -> Self {
        Self {
            epoch: AtomicU64::new(0),
            kind: AtomicU32::new(0),
            total: AtomicUsize::new(0),
            next: AtomicUsize::new(0),
            items_done: AtomicUsize::new(0),
        }
    }
}

/// Состояние текущего задания, разделяемое между рабочими потоками пула.
struct PoolShared {
    mailbox_ptr: usize,
    shutdown: AtomicBool,
    /// Монотонно растущий номер фазы; рабочие крутятся на нём и берут задачи
    /// из `phases[ep & (PHASE_SLOTS - 1)]`.
    epoch: AtomicU64,
    phases: [PhaseSlot; PHASE_SLOTS],
    /// Актуальные параметры задания (пишет лидер до публикации `epoch`).
    job_rows: AtomicUsize,
    job_h: AtomicUsize,
    job_inter: AtomicUsize,
    job_pairs: AtomicUsize,
    job_act_kind: AtomicU32,
    job_act_clamp: AtomicU32,
    job_gu_bytes: AtomicUsize,
    job_gu_s_bytes: AtomicUsize,
    job_dn_bytes: AtomicUsize,
    job_dn_s_bytes: AtomicUsize,
    job_step_tiles: AtomicUsize,
    /// Предвыделенные скретчи (без аллокаций на шаге).
    acts_in: [UnsafeCell<ActQ>; ZC_CPU_MAX_ROWS],
    acts_dn: [UnsafeCell<ActQ>; ZC_CPU_MAX_PAIRS],
    gu_out: UnsafeCell<Vec<f32>>,
    dn_out: UnsafeCell<Vec<f32>>,
}

// SAFETY: доступ к ячейкам скретча строго разделён фазами (`items_done == total`):
// в каждой фазе каждый рабочий пишет только в свой уникальный индекс `ci`/`p`.
unsafe impl Sync for PoolShared {}
unsafe impl Send for PoolShared {}

const PHASE_GU_TILED: u32 = 2;
const PHASE_DN_TILED: u32 = 4;
const PHASE_PAIR_FULL: u32 = 5;

impl PoolShared {
    #[inline(always)]
    unsafe fn mailbox(&self) -> &ZcCpuMailbox {
        &*(self.mailbox_ptr as *const ZcCpuMailbox)
    }

    #[inline(always)]
    unsafe fn mailbox_mut(&self) -> &mut ZcCpuMailbox {
        &mut *(self.mailbox_ptr as *mut ZcCpuMailbox)
    }

    /// Запустить фазу на пуле (без барьера по числу потоков — ждём только `items_done == total`).
    fn run_phase(&self, kind: u32, total: usize) {
        if total == 0 {
            return;
        }
        let next_ep = self.epoch.load(Ordering::Relaxed) + 1;
        let slot = &self.phases[(next_ep as usize) & (PHASE_SLOTS - 1)];
        slot.kind.store(kind, Ordering::Relaxed);
        slot.total.store(total, Ordering::Relaxed);
        slot.next.store(0, Ordering::Relaxed);
        slot.items_done.store(0, Ordering::Relaxed);
        slot.epoch.store(next_ep, Ordering::Release);
        // Будим воркеров.
        self.epoch.store(next_ep, Ordering::Release);
        // Лидер сам участвует в разборе чанков!
        self.execute_slot(slot, next_ep);
        // Ждём завершения всех элементов (устойчиво к вытеснению любого воркера ОС!).
        while slot.items_done.load(Ordering::Acquire) < total {
            spin_pause();
        }
    }

    fn execute_slot(&self, slot: &PhaseSlot, expected_ep: u64) {
        if slot.epoch.load(Ordering::Acquire) != expected_ep {
            return;
        }
        let kind = slot.kind.load(Ordering::Relaxed);
        let total = slot.total.load(Ordering::Relaxed);
        let mb = unsafe { self.mailbox() };
        let h = self.job_h.load(Ordering::Relaxed);
        let inter = self.job_inter.load(Ordering::Relaxed);
        let gu_n = 2 * inter;
        let gu_bytes = self.job_gu_bytes.load(Ordering::Relaxed);
        let gu_s_bytes = self.job_gu_s_bytes.load(Ordering::Relaxed);
        let dn_bytes = self.job_dn_bytes.load(Ordering::Relaxed);
        let dn_s_bytes = self.job_dn_s_bytes.load(Ordering::Relaxed);

        match kind {
            PHASE_GU_TILED => {
                let step = self.job_step_tiles.load(Ordering::Relaxed);
                let gu_tiles = gu_n / 16;
                let chunks_per_pair = gu_tiles.div_ceil(step);
                let gu_out_ptr = unsafe { (*self.gu_out.get()).as_mut_ptr() };
                loop {
                    let ci = slot.next.fetch_add(1, Ordering::Relaxed);
                    if ci >= total {
                        break;
                    }
                    let p = ci / chunks_per_pair;
                    let mb0 = (ci % chunks_per_pair) * step;
                    let mb1 = (mb0 + step).min(gu_tiles);
                    let tok = mb.tok_idx[p] as usize;
                    let act = unsafe { &*self.acts_in[tok].get() };
                    let gu_p = unsafe { std::slice::from_raw_parts(mb.gu_p[p] as *const u8, gu_bytes) };
                    let gu_s = unsafe { std::slice::from_raw_parts(mb.gu_s[p] as *const u8, gu_s_bytes) };
                    let out = unsafe {
                        std::slice::from_raw_parts_mut(gu_out_ptr.add(p * gu_n + mb0 * 16), (mb1 - mb0) * 16)
                    };
                    gemv_shuf(gu_p, gu_s, gu_n, act, mb0, mb1, out);
                    slot.items_done.fetch_add(1, Ordering::Release);
                }
            }
            PHASE_DN_TILED => {
                let step = self.job_step_tiles.load(Ordering::Relaxed);
                let dn_tiles = h / 16;
                let chunks_per_pair = dn_tiles.div_ceil(step);
                let dn_out_ptr = unsafe { (*self.dn_out.get()).as_mut_ptr() };
                loop {
                    let ci = slot.next.fetch_add(1, Ordering::Relaxed);
                    if ci >= total {
                        break;
                    }
                    let p = ci / chunks_per_pair;
                    let mb0 = (ci % chunks_per_pair) * step;
                    let mb1 = (mb0 + step).min(dn_tiles);
                    let act = unsafe { &*self.acts_dn[p].get() };
                    let dn_p = unsafe { std::slice::from_raw_parts(mb.dn_p[p] as *const u8, dn_bytes) };
                    let dn_s = unsafe { std::slice::from_raw_parts(mb.dn_s[p] as *const u8, dn_s_bytes) };
                    let out = unsafe {
                        std::slice::from_raw_parts_mut(dn_out_ptr.add(p * h + mb0 * 16), (mb1 - mb0) * 16)
                    };
                    gemv_shuf(dn_p, dn_s, h, act, mb0, mb1, out);
                    slot.items_done.fetch_add(1, Ordering::Release);
                }
            }
            PHASE_PAIR_FULL => {
                let act_kind = self.job_act_kind.load(Ordering::Relaxed);
                let clamp = f32::from_bits(self.job_act_clamp.load(Ordering::Relaxed));
                let gu_tiles = gu_n / 16;
                let dn_tiles = h / 16;
                let dn_out_ptr = unsafe { (*self.dn_out.get()).as_mut_ptr() };
                let mut y = [0f32; ZC_CPU_MAX_GU_N];
                let mut hh = [0f32; ZC_CPU_MAX_GU_N / 2];
                let mut act_dn = ActQ::with_capacity(inter.max(64));
                loop {
                    let p = slot.next.fetch_add(1, Ordering::Relaxed);
                    if p >= total {
                        break;
                    }
                    let tok = mb.tok_idx[p] as usize;
                    let act_in = unsafe { &*self.acts_in[tok].get() };
                    let gu_p = unsafe { std::slice::from_raw_parts(mb.gu_p[p] as *const u8, gu_bytes) };
                    let gu_s = unsafe { std::slice::from_raw_parts(mb.gu_s[p] as *const u8, gu_s_bytes) };
                    gemv_shuf(gu_p, gu_s, gu_n, act_in, 0, gu_tiles, &mut y[..gu_n]);
                    for k in 0..inter {
                        hh[k] = silu_mul(y[k], y[inter + k], act_kind, clamp);
                    }
                    act_dn.fill_from_slice(&hh[..inter]);
                    let dn_p = unsafe { std::slice::from_raw_parts(mb.dn_p[p] as *const u8, dn_bytes) };
                    let dn_s = unsafe { std::slice::from_raw_parts(mb.dn_s[p] as *const u8, dn_s_bytes) };
                    let out = unsafe { std::slice::from_raw_parts_mut(dn_out_ptr.add(p * h), h) };
                    gemv_shuf(dn_p, dn_s, h, &act_dn, 0, dn_tiles, out);
                    slot.items_done.fetch_add(1, Ordering::Release);
                }
            }
            _ => {}
        }
    }
}

/// Персистентный пул CPU с mapped pinned-буфером [`ZcCpuMailbox`].
pub struct ZcCpuPool {
    _buf: PinnedBuf,
    dev_ptr: u64,
    shared: Arc<PoolShared>,
}

impl ZcCpuPool {
    /// Глобальный пул (создаётся лениво один раз на процесс при первом zero-copy слое).
    /// `None` — CUDA mapped pinned memory недоступна.
    pub fn global() -> Option<&'static Self> {
        static POOL: OnceLock<Option<ZcCpuPool>> = OnceLock::new();
        POOL.get_or_init(Self::new).as_ref()
    }

    /// Адрес [`ZcCpuMailbox`] в адресном пространстве GPU (`CUdeviceptr`).
    pub fn mailbox_dev_ptr(&self) -> u64 {
        self.dev_ptr
    }

    fn new() -> Option<Self> {
        let size = std::mem::size_of::<ZcCpuMailbox>();
        let buf = PinnedBuf::new_mapped(size);
        let dev_ptr = buf.device_ptr()?;
        let host_ptr = buf.as_ptr() as usize;
        if host_ptr % 64 != 0 {
            return None;
        }
        // 16 потоков (2/3 ядер): насыщают DDR5 без конкуренции с драйвером CUDA и ОС.
        let avail = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
        let n_workers = (avail * 2 / 3).clamp(4, 16);

        let shared = Arc::new(PoolShared {
            mailbox_ptr: host_ptr,
            shutdown: AtomicBool::new(false),
            epoch: AtomicU64::new(0),
            phases: std::array::from_fn(|_| PhaseSlot::new()),
            job_rows: AtomicUsize::new(0),
            job_h: AtomicUsize::new(0),
            job_inter: AtomicUsize::new(0),
            job_pairs: AtomicUsize::new(0),
            job_act_kind: AtomicU32::new(0),
            job_act_clamp: AtomicU32::new(0),
            job_gu_bytes: AtomicUsize::new(0),
            job_gu_s_bytes: AtomicUsize::new(0),
            job_dn_bytes: AtomicUsize::new(0),
            job_dn_s_bytes: AtomicUsize::new(0),
            job_step_tiles: AtomicUsize::new(4),
            acts_in: std::array::from_fn(|_| UnsafeCell::new(ActQ::with_capacity(ZC_CPU_MAX_H))),
            acts_dn: std::array::from_fn(|_| UnsafeCell::new(ActQ::with_capacity(ZC_CPU_MAX_GU_N / 2))),
            gu_out: UnsafeCell::new(vec![0f32; ZC_CPU_MAX_PAIRS * ZC_CPU_MAX_GU_N]),
            dn_out: UnsafeCell::new(vec![0f32; ZC_CPU_MAX_PAIRS * ZC_CPU_MAX_H]),
        });

        for wi in 1..n_workers {
            let s = shared.clone();
            let _ = std::thread::Builder::new()
                .name(format!("zc-cpu-{wi}"))
                .spawn(move || worker_loop(s));
        }

        {
            let s = shared.clone();
            let _ = std::thread::Builder::new()
                .name("zc-cpu-leader".into())
                .spawn(move || leader_loop(s));
        }

        Some(Self { _buf: buf, dev_ptr, shared })
    }
}

impl Drop for ZcCpuPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        self.shared.epoch.fetch_add(1, Ordering::Release);
    }
}

fn worker_loop(s: Arc<PoolShared>) {
    let mut last_epoch = 0u64;
    let mut idle_spins = 0u32;
    loop {
        let ep = s.epoch.load(Ordering::Acquire);
        if ep == last_epoch {
            if s.shutdown.load(Ordering::Relaxed) {
                return;
            }
            if idle_spins < 400_000 {
                idle_spins += 1;
                spin_pause();
            } else {
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
            continue;
        }
        if s.shutdown.load(Ordering::Relaxed) {
            return;
        }
        last_epoch = ep;
        idle_spins = 0;
        let slot = &s.phases[(ep as usize) & (PHASE_SLOTS - 1)];
        s.execute_slot(slot, ep);
    }
}

fn leader_loop(s: Arc<PoolShared>) {
    let mut last_seq = 0u32;
    let mut idle_spins = 0u32;
    let mut tmp_x = [0f32; ZC_CPU_MAX_H];
    let mut tmp_hh = [0f32; ZC_CPU_MAX_GU_N / 2];
    loop {
        let mb = unsafe { s.mailbox() };
        let seq = mb.req_seq.load(Ordering::Acquire);
        if seq == last_seq {
            if s.shutdown.load(Ordering::Relaxed) {
                return;
            }
            if idle_spins < 500_000 {
                idle_spins += 1;
                spin_pause();
            } else {
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
            continue;
        }
        last_seq = seq;
        idle_spins = 0;

        let rows = (mb.rows as usize).min(ZC_CPU_MAX_ROWS);
        let h = (mb.h as usize).min(ZC_CPU_MAX_H);
        let inter = (mb.inter as usize).min(ZC_CPU_MAX_GU_N / 2);
        let n_pairs = (mb.n_pairs as usize).min(ZC_CPU_MAX_PAIRS);

        if rows > 0 && h >= 64 && inter >= 64 && n_pairs > 0 && h % 64 == 0 && inter % 64 == 0 {
            let x_dtype = mb.x_dtype;
            let act_kind = mb.act_kind;
            let act_clamp = mb.act_clamp;

            s.job_rows.store(rows, Ordering::Relaxed);
            s.job_h.store(h, Ordering::Relaxed);
            s.job_inter.store(inter, Ordering::Relaxed);
            s.job_pairs.store(n_pairs, Ordering::Relaxed);
            s.job_act_kind.store(act_kind, Ordering::Relaxed);
            s.job_act_clamp.store(act_clamp.to_bits(), Ordering::Relaxed);
            s.job_gu_bytes.store(mb.gu_bytes as usize, Ordering::Relaxed);
            s.job_gu_s_bytes.store(mb.gu_s_bytes as usize, Ordering::Relaxed);
            s.job_dn_bytes.store(mb.dn_bytes as usize, Ordering::Relaxed);
            s.job_dn_s_bytes.store(mb.dn_s_bytes as usize, Ordering::Relaxed);

            // 1) Квантуем входные строки x[0..rows] в ActQ прямо в лидере (~4 мкс, без барьера).
            for r in 0..rows {
                let src = &mb.x_in[r * h..r * h + h];
                if x_dtype == 1 {
                    for i in 0..h {
                        tmp_x[i] = bf16_bits_to_f32(src[i]);
                    }
                } else {
                    for i in 0..h {
                        tmp_x[i] = f16_bits_to_f32(src[i]);
                    }
                }
                unsafe {
                    (*s.acts_in[r].get()).fill_from_slice(&tmp_x[..h]);
                }
            }

            let gu_n = 2 * inter;
            let gu_tiles = gu_n / 16;
            let dn_tiles = h / 16;

            if n_pairs < 16 {
                let gu_step = 4usize.min(gu_tiles).max(1);
                s.job_step_tiles.store(gu_step, Ordering::Relaxed);
                s.run_phase(PHASE_GU_TILED, n_pairs * gu_tiles.div_ceil(gu_step));

                // SiLU + ActQ для down в лидере (~3 мкс, без барьера).
                let gu_out_ptr = unsafe { (*s.gu_out.get()).as_ptr() };
                for p in 0..n_pairs {
                    let y = unsafe { std::slice::from_raw_parts(gu_out_ptr.add(p * gu_n), gu_n) };
                    for k in 0..inter {
                        tmp_hh[k] = silu_mul(y[k], y[inter + k], act_kind, act_clamp);
                    }
                    unsafe {
                        (*s.acts_dn[p].get()).fill_from_slice(&tmp_hh[..inter]);
                    }
                }

                let dn_step = 8usize.min(dn_tiles).max(1);
                s.job_step_tiles.store(dn_step, Ordering::Relaxed);
                s.run_phase(PHASE_DN_TILED, n_pairs * dn_tiles.div_ceil(dn_step));
            } else {
                s.run_phase(PHASE_PAIR_FULL, n_pairs);
            }

            // Редукция в y_out[rows, h] в лидере (rows <= 6, h = 3072 → ~3 мкс, без барьера).
            let dn_out_ptr = unsafe { (*s.dn_out.get()).as_ptr() };
            let y_out = unsafe { &mut s.mailbox_mut().y_out[..rows * h] };
            y_out.fill(0.0);
            for p in 0..n_pairs {
                let tok = mb.tok_idx[p] as usize;
                if tok < rows {
                    let w = mb.weight[p];
                    let src = unsafe { std::slice::from_raw_parts(dn_out_ptr.add(p * h), h) };
                    let dst = &mut y_out[tok * h..tok * h + h];
                    for i in 0..h {
                        dst[i] += w * src[i];
                    }
                }
            }
        }

        mb.done_seq.store(seq, Ordering::Release);
    }
}
