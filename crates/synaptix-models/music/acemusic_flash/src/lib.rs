pub mod config;
pub mod decoder;
pub mod dit;
pub mod lm;
pub mod loader;
pub mod pipeline;
pub mod prompt;
pub mod qwen35;

pub use config::{FlashConfig, FlowSampler, SamplingStage, StageSampling};
pub use pipeline::{AceMusicFlash, FlashOutput, FlashRequest};

#[derive(Debug, thiserror::Error)]
pub enum FlashError {
    #[error("load: {0}")]
    Load(String),
    #[error("input: {0}")]
    Input(String),
    #[error("cancelled")]
    Cancelled,
    #[error(transparent)]
    Core(#[from] synaptix_core::error::SynaptixError),
}

pub type R<T> = Result<T, FlashError>;
