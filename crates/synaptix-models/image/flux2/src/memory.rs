//! Память FLUX.2: замеры VRAM/RAM, возврат пулов драйверу, запасы.
//!
//! Цель — вся линейка (dev 32B + Mistral 24B, klein 4B/9B) на карте от
//! ~7 ГБ: что не влезло в VRAM, стримится — блоки DiT из пиннованной копии
//! на хосте или прямо из mmap-источника, слои энкодера только из источника.

use synaptix_core::device::cuda::WeightsAllocGuard;
use synaptix_core::device::Device;

/// Свободная VRAM устройства (для CPU — `usize::MAX`).
pub fn free_vram(device: Device) -> usize {
    match device {
        Device::Cuda(ord) => synaptix_core::device::cuda::mem_info(ord).map(|(f, _)| f).unwrap_or(0),
        _ => usize::MAX,
    }
}

/// Вернуть драйверу свободное во ВСЕХ пулах устройства (веса без
/// [`WeightsAllocGuard`] и активации живут в пуле активаций, который сам
/// ничего не отдаёт).
pub fn release_pools(device: Device) {
    if let Device::Cuda(ord) = device {
        let _ = synaptix_core::device::cuda::synchronize_all(ord);
        let _ = synaptix_core::memory::cuda_pool::hard_trim_all_pools_device(ord);
    }
}

/// Веса — в weights-пул; на выходе staging загрузки отдаётся драйверу.
pub fn weights_guard(device: Device) -> WeightsAllocGuard {
    WeightsAllocGuard::for_device(device)
}

/// `MemAvailable` из `/proc/meminfo` (байты); `None`, если не прочитать.
pub fn host_available() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    s.lines()
        .find(|l| l.starts_with("MemAvailable:"))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|v| v.parse::<u64>().ok())
        .map(|kb| kb * 1024)
}

/// Запас VRAM под рабочий стол: карта одна на модель и композитор, при
/// сотнях свободных мегабайт KWin начинает ронять atomic commit.
pub const DESKTOP_MARGIN: usize = 1_000_000_000;

/// Оценка пиковых активаций DiT на прогон в `tokens` токенов (текст +
/// латент + референсы): самый широкий тензор — выход `to_qkv_mlp_proj`
/// single-блока `[S, 3·inner + 2·mlp]` плюс его куски и конкатенация.
pub fn dit_activation_bytes(tokens: usize, inner: usize, mlp_hidden: usize) -> usize {
    let row = 3 * inner + 2 * mlp_hidden; // выход fused-проекции
    let per_token = 2 * (2 * row + (inner + mlp_hidden) + 6 * inner);
    tokens * per_token + 256 * (1 << 20)
}

/// Блок DiT, который умеет переехать на другое устройство целиком.
pub trait Streamable: Sized + Send + Sync {
    fn to_device(&self, device: Device) -> synaptix_core::error::Result<Self>;
}

/// Где лежит блок: на карте или пиннованной копией на хосте.
pub enum Slot<B> {
    Device(B),
    Host(B),
}

impl<B: Streamable> Slot<B> {
    /// Загрузить блок `load()` на карту и, если `host`, переложить его в
    /// пиннованную память хоста (квант делается один раз — на карте).
    pub fn place(device: Device, host: bool, load: impl FnOnce() -> synaptix_core::error::Result<B>) -> synaptix_core::error::Result<Self> {
        let blk = load()?;
        if !host {
            return Ok(Slot::Device(blk));
        }
        synaptix_core::device::cuda::set_offload_pinned(true);
        let h = blk.to_device(Device::Cpu);
        synaptix_core::device::cuda::set_offload_pinned(false);
        drop(blk);
        release_pools(device);
        Ok(Slot::Host(h?))
    }
}

/// Проход по блокам: резидентные как есть, остальные приезжают с хоста,
/// следующий — на loader-стриме параллельно счёту текущего.
pub fn for_each_streamed<B, F>(slots: &[Slot<B>], device: Device, mut body: F) -> synaptix_core::error::Result<()>
where
    B: Streamable,
    F: FnMut(usize, &B) -> synaptix_core::error::Result<()>,
{
    use synaptix_core::error::SynaptixError;
    let off: Vec<usize> = (0..slots.len()).filter(|&i| matches!(slots[i], Slot::Host(_))).collect();
    if off.is_empty() {
        for (i, s) in slots.iter().enumerate() {
            if let Slot::Device(b) = s {
                body(i, b)?;
            }
        }
        return Ok(());
    }
    let ord = match device {
        Device::Cuda(o) => o,
        _ => return Err(SynaptixError::Other("стриминг блоков только на CUDA".into())),
    };
    let ls = synaptix_core::device::cuda::loader_stream(ord)?;
    let stage = |i: usize| -> synaptix_core::error::Result<B> {
        match &slots[i] {
            Slot::Host(b) => b.to_device(device),
            Slot::Device(_) => Err(SynaptixError::Other(format!("блок {i} и так на карте"))),
        }
    };
    synaptix_core::device::cuda::set_offload_pinned(true);
    let mut staged = Some(stage(off[0]));
    let mut k = 0usize;
    let mut result = Ok(());
    for (i, slot) in slots.iter().enumerate() {
        if let Slot::Device(b) = slot {
            if let Err(e) = body(i, b) {
                result = Err(e);
                break;
            }
            continue;
        }
        let cur = match staged.take() {
            Some(Ok(b)) => b,
            Some(Err(e)) => {
                result = Err(e);
                break;
            }
            None => {
                result = Err(SynaptixError::Other("блок не доставлен".into()));
                break;
            }
        };
        let next = off.get(k + 1).copied();
        k += 1;
        let lsc = ls.clone();
        let stage = &stage;
        let (step, nxt) = std::thread::scope(|sp| {
            let h = next.map(|j| {
                sp.spawn(move || {
                    synaptix_core::device::cuda::set_alloc_stream(Some(lsc.clone()));
                    synaptix_core::device::cuda::set_offload_pinned(true);
                    let r = stage(j);
                    let _ = lsc.synchronize();
                    synaptix_core::device::cuda::set_offload_pinned(false);
                    synaptix_core::device::cuda::set_alloc_stream(None);
                    r
                })
            });
            let step = body(i, &cur);
            let nxt = h.map(|h| h.join().unwrap_or_else(|_| Err(SynaptixError::Other("поток префетча блока упал".into()))));
            (step, nxt)
        });
        // Освобождение буферов блока стоит в хвосте compute-стрима.
        if let Ok(cs) = synaptix_core::device::cuda::default_stream(ord) {
            let _ = cs.synchronize();
        }
        drop(cur);
        if let Err(e) = step {
            result = Err(e);
            break;
        }
        staged = nxt;
    }
    synaptix_core::device::cuda::set_offload_pinned(false);
    result
}
