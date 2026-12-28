//! synaptix-vfx — видеофильтры на GPU в реальном времени для плеера: повышение разрешения и
//! интерполяция кадров. Свои ядра CUDA (`vfx.cu`: свёртка на тензорных ядрах со слитым эпилогом),
//! веса — `.syn` или safetensors с `arch` в метаданных.
//!
//! Поток: кадры RGBA8 по порядку → [`Upscaler::push`] → увеличенные кадры через `emit` (сразу или с
//! задержкой окна у видеомоделей). Перемотка — [`Upscaler::reset`].

pub mod compact;
#[cfg(feature = "kandinsky")]
pub mod kandinsky;
pub mod gpu;
pub mod nanovsr;
pub mod plksr;
pub mod rife;
pub mod span;
pub mod tensor;
#[cfg(feature = "vovr")]
pub mod vovr;
pub mod weights;

use std::path::Path;
use std::sync::Arc;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("CUDA: {0}")]
    Cuda(String),
    #[error("веса: {0}")]
    Weights(String),
    #[error("{0}")]
    Unsupported(String),
}

pub type Result<T> = std::result::Result<T, Error>;

/// Кадр на выходе фильтра (живёт до следующего вызова).
pub struct Frame<'a> {
    pub rgba: &'a [u8],
    pub width: u32,
    pub height: u32,
}

/// Повышение разрешения потока кадров.
pub trait Upscaler: Send {
    fn name(&self) -> &str;
    /// Во сколько раз больше кадр на выходе.
    fn scale(&self) -> u32;
    /// На сколько кадров выход отстаёт от входа (0 — покадровая модель).
    fn latency(&self) -> usize {
        0
    }
    /// Следующий кадр RGBA8 `width×height`; готовые кадры — через `emit` по порядку.
    fn push(&mut self, rgba: &[u8], width: u32, height: u32, emit: &mut dyn FnMut(Frame)) -> Result<()>;
    /// Конец потока: отдать придержанные кадры.
    fn flush(&mut self, _emit: &mut dyn FnMut(Frame)) -> Result<()> {
        Ok(())
    }
    /// Перемотка: забыть придержанные кадры и состояние.
    fn reset(&mut self);
}

/// Открыть модель повышения разрешения по `arch` из метаданных весов.
pub fn open_upscaler(path: &Path, ordinal: usize) -> Result<Box<dyn Upscaler>> {
    open_upscaler_scaled(path, ordinal, 0)
}

/// Как [`open_upscaler`], с желаемым масштабом для моделей с несколькими
/// (`0` — свой по умолчанию). Диффузионные Kandinsky 6 VSR (×2 / ×4) и VOVR
/// (×1…×4) узнаются по `arch` бандла до чтения весов.
pub fn open_upscaler_scaled(path: &Path, ordinal: usize, scale: u32) -> Result<Box<dyn Upscaler>> {
    #[cfg(feature = "kandinsky")]
    if bundle_arch(path).as_deref() == Some(kandinsky::ARCH) {
        return Ok(Box::new(kandinsky::Kandinsky::open(path, ordinal, if scale == 0 { 2 } else { scale })?));
    }
    #[cfg(feature = "vovr")]
    if bundle_arch(path).as_deref() == Some(vovr::ARCH) {
        return Ok(Box::new(vovr::Vovr::open(path, ordinal, if scale == 0 { 2 } else { scale })?));
    }
    let w = weights::Weights::open(path)?;
    let g = gpu::Gpu::new(ordinal)?;
    open_with(g, &w)
}

pub fn open_with(g: Arc<gpu::Gpu>, w: &weights::Weights) -> Result<Box<dyn Upscaler>> {
    match w.arch() {
        "nanovsr" => Ok(Box::new(nanovsr::NanoVsr::load(g, w)?)),
        "span" => Ok(Box::new(span::Span::load(g, w)?)),
        "realplksr" => Ok(Box::new(plksr::RealPlksr::load(g, w)?)),
        "compact" => Ok(Box::new(compact::Compact::load(g, w)?)),
        a => Err(Error::Unsupported(format!("неизвестная модель «{a}»"))),
    }
}

/// `arch` из метаданных `.syn`-бандла (без чтения весов).
pub fn bundle_arch(path: &Path) -> Option<String> {
    if path.extension().is_none_or(|e| e != "syn") {
        return None;
    }
    synaptix_bundle::Bundle::open(path).ok().map(|b| b.meta().arch.clone())
}

/// Модель офлайн-класса (слишком медленна для просмотра в реальном времени).
pub fn is_offline_arch(arch: &str) -> bool {
    matches!(arch, "kandinsky_vsr" | "vovr")
}
