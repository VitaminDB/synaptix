//! Kandinsky ImageSR 2.0 (kandinskylab, 2026): улучшение картинки в родном
//! разрешении (×1) и увеличение ×2/×4 за один шаг потока. Нативно на synaptix.
//!
//! Устройство (по `kandinsky_image_sr.KandinskyImageSRPipeline`):
//! - картинка режется на плитки по 1024 выходных пикселей с перекрытием 25 %;
//!   при ×2/×4 плитка сначала растягивается бикубикой ([`image`]);
//! - VAE FLUX.1 кодирует плитку (мода распределения, `·scaling` без сдвига);
//! - DiT Kandinsky 5 (50 блоков, нулевой текст запечён в таблицы) один раз
//!   предсказывает скорость `v` при шаге `t` ([`transformer`]);
//! - исправленный латент `lq − t·v` декодируется, плитки сводятся окнами
//!   Ханна с единицами у краёв картинки ([`pipeline`]).
//!
//! «Креативность» 0..8 выбирает `t` из запечённых шагов ([`config`]).

pub mod config;
pub mod image;
pub mod pipeline;
pub mod transformer;

pub use config::{creativity_timestep, DitConfig, PipelineConfig, DEFAULT_CREATIVITY};
pub use image::Planar;
pub use pipeline::{KandinskySr, SrStats};

/// Метка архитектуры бандла.
pub const ARCH: &str = "kandinsky_image_sr";

pub type Result<T> = std::result::Result<T, KandinskySrError>;

#[derive(Debug, thiserror::Error)]
pub enum KandinskySrError {
    #[error("load: {0}")]
    Load(String),
    #[error("config: {0}")]
    Config(String),
    #[error("image: {0}")]
    Image(String),
    #[error("tensor: {0}")]
    Tensor(#[from] synaptix_core::error::SynaptixError),
}

impl From<synaptix_image_qwen::QwenImageError> for KandinskySrError {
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
