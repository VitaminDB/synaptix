//! VOVR (VCLab-PolyU, 2026): восстановление и увеличение видео одношаговой
//! диффузией. Нативно на synaptix, вариант «Fast» из выпуска авторов.
//!
//! Устройство:
//! - кадр растягивается билинейно до размера выхода и кодируется потоковым
//!   энкодером TAE-bi ([`tae`]): 8× по стороне, 4× по времени, запас вперёд 3 латента;
//! - DiT ([`transformer`], 30 блоков, d = 1536) за один шаг (t = 1) превращает шум
//!   в чистый латент плитками 512×512 и кусками по 2 латента; прошлый кусок виден
//!   через кэш ключей/значений, содержание плитки — через признаки DINOv2 ([`dino`]);
//! - плитки сводятся в латенте косинусными весами, декодер TAE-bi с подмешанным
//!   исходным кадром ([`tae::Decoder`]) восстанавливает кадр целиком.
//!
//! Всё потоковое: [`pipeline::VovrStream`] принимает кадры по одному и отдаёт
//! готовые с задержкой около 30 кадров; длина видео не ограничена.

pub mod dino;
pub mod pipeline;
pub mod resize;
pub mod tae;
pub mod transformer;

pub use pipeline::{Vovr, VovrStats, VovrStream};

/// Метка архитектуры бандла.
pub const ARCH: &str = "vovr";

pub type Result<T> = std::result::Result<T, VovrError>;

#[derive(Debug, thiserror::Error)]
pub enum VovrError {
    #[error("load: {0}")]
    Load(String),
    #[error("config: {0}")]
    Config(String),
    #[error("tensor: {0}")]
    Tensor(#[from] synaptix_core::error::SynaptixError),
    #[error("отменено")]
    Cancelled,
}

impl VovrError {
    /// Не хватило видеопамяти (её могли занять и другие процессы) — можно повторить.
    pub fn is_oom(&self) -> bool {
        let s = self.to_string();
        ["OUT_OF_MEMORY", "OOM", "out of memory"].iter().any(|p| s.contains(p))
    }
}

impl From<synaptix_image_qwen::QwenImageError> for VovrError {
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
