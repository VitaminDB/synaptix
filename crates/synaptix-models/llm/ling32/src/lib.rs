//! Ling-3.2-Air (`bailing_moe_v3_vl`): гибрид KDA + Absorbed MLA + MoE 512/8 (NVFP4 + MXFP8).

pub mod config;
pub mod convert;
pub mod kern;
pub mod loader;
pub mod model;
pub mod pipeline;
pub mod vision;

pub use config::Ling32Config;
pub use convert::convert_hf_to_syn;
pub use loader::{Ling32Weights, LoadError};
pub use model::{Ling32Model, ModelCache};
pub use pipeline::{Ling32Pipeline, Ling32Session, PipelineError};
pub use vision::{Ling32MediaInput, Ling32VideoInfo, Ling32Vision};
