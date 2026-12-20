//! Ideogram 4.6 dev (Ideogram AI) — правка картинок по одному или
//! нескольким референсам и картинка по тексту, нативно на synaptix.
//!
//! Устройство (по исходникам `ideogram-oss/ideogram4.6`):
//! - текст кодирует Qwen3-VL-8B-Instruct (только языковая часть):
//!   скрытые состояния 13 слоёв склеиваются в признак на 53248;
//! - однопоточный DiT на 34 блока: текст, токены референсов (латент VAE
//!   пакетом 4×4) и шум (пакет 2×2) — одна последовательность с MRoPE;
//! - 12 шагов Эйлера без CFG по логит-нормальному расписанию, сдвинутому
//!   по площади картинки;
//! - VAE FLUX.2 (32 канала) со своей нормировкой латента.
//!
//! Источник (каталог diffusers или `.syn`), энкодер текста и VAE —
//! общие с [`synaptix_image_flux2`].

pub mod caption;
pub mod config;
pub mod latent_norm;
pub mod magic;
pub mod model;
pub mod schedule;
pub mod snapback;
pub mod transformer;
pub mod vae;

pub use config::IdeogramConfig;
pub use model::{IdeogramConditioning, IdeogramModel, IdeogramReferences, SampleParams};
pub use transformer::IdeogramTransformer;

pub type Result<T> = std::result::Result<T, IdeogramError>;

#[derive(Debug, thiserror::Error)]
pub enum IdeogramError {
    #[error("load: {0}")]
    Load(String),
    #[error("tokenizer: {0}")]
    Tokenizer(String),
    #[error("config: {0}")]
    Config(String),
    #[error("tensor: {0}")]
    Tensor(#[from] synaptix_core::error::SynaptixError),
    #[error("diffusion: {0}")]
    Diffusion(#[from] synaptix_diffusion::DiffusionError),
    #[error("отменено")]
    Cancelled,
}
