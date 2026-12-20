//! `.syn` — single-file model bundle format.
//!
//! Layout: fixed `FileHeader` (64B) → variable chunks → CBOR central directory
//! → fixed `Footer` (40B) at EOF.
//!
//! Reader path is zero-copy: a single `mmap` over the whole file. Callers
//! get byte slices for each component and feed them into their own tensor
//! backend (synaptix-core / safetensors).
//!
//! Editing is O(cdir_size) — tombstone the entry, rewrite cdir + footer.
//! The tensor payload is never touched on a `remove_file`.

pub mod cdir;
pub mod chunk;
pub mod error;
pub mod header;
#[cfg(feature = "quant")]
pub mod inspect;
#[cfg(feature = "quant")]
pub mod pack_plan;
pub mod path;
#[cfg(feature = "quant")]
pub mod quant_layout;
pub mod quantized;
pub mod stream;

mod bundle;
mod builder;
mod editor;
mod resolver;


pub use bundle::{Bundle, DirEntry};
#[cfg(feature = "quant")]
pub use pack_plan::{scan_collection, scan_source, FoundItem, PackPlan, SourceCandidate};
pub use builder::{
    resolve_safetensors_in_dir, BundleBuilder, ProgressCallback, ProgressEvent,
};

pub fn available_space(path: impl AsRef<std::path::Path>) -> Result<u64> {
    fs4::available_space(path).map_err(Error::Io)
}
pub use cdir::{BundleMeta, CdirFormat, ChunkEntry, ChunkStatus, ChunkType, FileTag, LoraOverlay, RefSpec};
pub use editor::{compact, BundleEditor};
pub use error::{Error, Result};
#[cfg(feature = "quant")]
pub use quant_layout::{QuantEntry, QuantManifest};
pub use quantized::{QuantizedChunkHeader, QUANT_FORMAT_FP8E4M3, QUANTIZED_CHUNK_NAME};
pub use stream::{safetensors_header, StDtype, StreamTensor, TensorStream};
pub use resolver::{FsResolver, RefResolver};

pub const SUPPORTED_MAJOR: u16 = 1;
pub const CURRENT_MINOR: u16 = 0;

pub const SUPPORTED_REQUIRED_CAPS: &[&str] = &[CAP_TENSOR_DELTA, CAP_QUANT_WEIGHTS, CAP_QUANT_GLOBALS];

pub const CAP_SHA256_MANIFEST: &str = "sha256-manifest";
pub const CAP_BLAKE3_MANIFEST: &str = "blake3-chunks";
pub const CAP_TENSOR_DELTA: &str = "tensor-delta-overlays";
/// Веса упакованы квантованными (NVFP4/MXFP8): вместо `<имя>` в
/// tensors-чанке лежат `<имя>.qpacked` и `<имя>.qscales`, а раскладку
/// описывает файл `quant_manifest.json`. Читатель без поддержки обязан
/// отказаться открывать бандл, а не искать тензоры под прежними именами.
pub const CAP_QUANT_WEIGHTS: &str = "syn-quant-v1";
/// У части квант-весов есть общий множитель тензора (ModelOpt NVFP4
/// `weight_scale_2`), записанный в `quant_globals.json`
/// ([`quant_layout::GLOBALS_NAME`]). Читатель, который его не применит,
/// посчитает веса в `1/множитель` раз крупнее — потому возможность
/// обязательная.
pub const CAP_QUANT_GLOBALS: &str = "syn-quant-globals-v1";
