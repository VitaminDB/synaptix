//! Kandinsky 6.0 Video Super-Resolution 2.0 (kandinskylab, 2026): увеличение
//! видео ×2 / ×2,25 / ×4. Нативно на synaptix.
//!
//! Устройство (по diffusers `Kandinsky6SRPipeline`):
//! - всё видео кодируется причинным K-VAE ([`vae`]) в латент (16× по стороне,
//!   4× по времени);
//! - латент режется на плитки, каждая увеличивается латентным увеличителем
//!   ([`upscaler`]) и смешивается с шумом (σ = 0,7);
//! - DiT ([`transformer`]) с разреженным вниманием NABLA делает два шага
//!   π-Flow ([`scheduler`]); плитки декодируются и сводятся окнами Ханна
//!   ([`pipeline`]).

pub mod config;
pub mod pipeline;
pub mod scheduler;
pub mod transformer;
pub mod upscaler;
pub mod vae;
pub mod vae_cl;

pub use pipeline::{KandinskyVsr, VsrStats};

/// Метка архитектуры бандла.
pub const ARCH: &str = "kandinsky_vsr";

pub type Result<T> = std::result::Result<T, KandinskyVsrError>;

#[derive(Debug, thiserror::Error)]
pub enum KandinskyVsrError {
    #[error("load: {0}")]
    Load(String),
    #[error("config: {0}")]
    Config(String),
    #[error("tensor: {0}")]
    Tensor(#[from] synaptix_core::error::SynaptixError),
    #[error("отменено")]
    Cancelled,
}

impl KandinskyVsrError {
    /// Не хватило видеопамяти (её могли занять и другие процессы) — можно повторить.
    pub fn is_oom(&self) -> bool {
        let s = self.to_string();
        ["OUT_OF_MEMORY", "OOM", "out of memory"].iter().any(|p| s.contains(p))
    }
}

impl From<synaptix_image_qwen::QwenImageError> for KandinskyVsrError {
    fn from(e: synaptix_image_qwen::QwenImageError) -> Self {
        use synaptix_image_qwen::QwenImageError as E;
        match e {
            E::Load(s) => Self::Load(s),
            E::Config(s) => Self::Config(s),
            E::Tensor(t) => Self::Tensor(t),
            other => Self::Load(other.to_string()),
        }
    }
}
