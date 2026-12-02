//! Unlimited-SVG (Baidu ERNIE, `baidu/Unlimited-SVG`) — растровая картинка →
//! редактируемый SVG-код. Раскладка DeepSeek-OCR: DeepEncoder (SAM ViT-B +
//! CLIP-L, 1057 эмбеддингов на картинку 2048×2048) и декодер DeepSeek-V2
//! (12 слоёв, MHA без MLA, MoE 64 эксперта top-6 + 2 общих, ~0,5B активных).
//! Порт `modeling_unlimitedsvg.py`, `deepencoder.py`, `modeling_deepseekv2.py`.
//!
//! Бандл: `synaptix convert <HF-каталог> model.syn --arch unlimited_svg`
//! (поштучные эксперты сводятся в стопки при сборке).

pub mod config;
pub mod encoder;
pub mod pipeline;
pub mod preprocess;
pub mod weights;

pub use config::UsvgConfig;
pub use encoder::DeepEncoder;
pub use pipeline::{default_generation, extract_svg, UnlimitedSvg, PROMPT_TAIL};
pub use preprocess::{prepare, prepare_dynamic, PreprocessError};

/// Имя архитектуры в бандле.
pub const ARCH: &str = "unlimited_svg";

#[derive(Debug, thiserror::Error)]
pub enum UsvgError {
    #[error("unlimited-svg: загрузка: {0}")]
    Load(String),
    #[error("unlimited-svg: счёт: {0}")]
    Forward(String),
    #[error("unlimited-svg: токенизатор: {0}")]
    Tokenize(String),
    #[error(transparent)]
    Preprocess(#[from] PreprocessError),
}
