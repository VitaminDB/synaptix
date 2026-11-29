//! GPT-OSS (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `model_type = "gpt_oss"`):
//!
//! - GQA внимание (64 Q / 8 KV, `head_dim = 64`) со смещениями `q/k/v/o` и
//!   обучаемыми синками `self_attn.sinks [NH]`;
//! - чередование слоёв `sliding_attention` (окно 128) и `full_attention`;
//! - YaRN RoPE (`rope_theta = 150000`, `factor = 32`, `original_max_position_embeddings = 4096`);
//! - MoE 128 экспертов / top-4 (`softmax(topk(x·W + b))`), нативные веса MXFP4
//!   (`ggml:mxfp4`), смещения `gate_up_proj_bias` и `down_proj_bias`, активация
//!   SwiGLU-OAI (`g = min(g, 7)`, `u = clamp(u, -7, 7)`, `g·σ(1.702·g)·(u + 1)`);
//! - декод MoE без синхронизаций с хостом (zero-copy из закреплённой RAM + слоты VRAM).

pub mod config;
pub mod convert;
pub mod kern;
pub mod loader;
pub mod model;
pub mod pipeline;

pub use config::GptOssConfig;
pub use model::{GptOssModel, ModelCache};
pub use pipeline::{GptOssPipeline, GptOssSession, PipelineError};
