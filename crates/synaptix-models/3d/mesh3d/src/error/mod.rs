use thiserror::Error;

#[derive(Debug, Error)]
pub enum Mesh3dError {
    #[error("core error: {0}")]
    Core(#[from] synaptix_core::error::SynaptixError),
    #[error("bundle error: {0}")]
    Bundle(#[from] synaptix_bundle::Error),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("image error: {0}")]
    Image(#[from] image::ImageError),
    #[error("safetensors error: {0}")]
    Safetensors(String),
    #[error("config error: {0}")]
    Config(String),
    #[error("model error: {0}")]
    Model(String),
}

pub type Result<T> = std::result::Result<T, Mesh3dError>;
