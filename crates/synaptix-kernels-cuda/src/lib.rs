pub mod attention;
pub mod conv;
pub mod backend;
pub use backend as cuda_backend;
pub mod elementwise;
pub mod fused;
pub mod gemm;
pub mod legacy;
pub mod reduction;
pub mod runtime;
pub mod ssm;
pub mod train;

pub use backend::{cuda_backend, ensure_registered};
pub use runtime::caps;

pub fn release_prefill_scratch() -> usize {
    ssm::chunk_scan::clear_chunk_scan_ws() + attention::linear_prefill::clear_linear_prefill_ws()
}

pub fn release_device_caches() -> (usize, usize) {
    let descs = gemm::nvfp4::clear_desc_cache();
    let scratch = gemm::dispatch::clear_mxfp8_scratch()
        + ssm::chunk_scan::clear_chunk_scan_ws()
        + attention::linear_prefill::clear_linear_prefill_ws();
    (descs, scratch)
}
