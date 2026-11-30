pub mod backend;
pub mod models;
pub mod ops;
pub mod runtime;
pub mod train;

pub use backend as cuda_backend;
pub use backend::{cuda_backend, ensure_registered};
pub use runtime::caps;

pub fn release_device_caches() -> (usize, usize) {
    (
        ops::gemm::nvfp4::gemm::clear_desc_cache(),
        ops::gemm::dispatch::clear_mxfp8_scratch(),
    )
}

pub fn release_prefill_scratch() -> usize {
    ops::gemm::dispatch::clear_mxfp8_scratch()
}
