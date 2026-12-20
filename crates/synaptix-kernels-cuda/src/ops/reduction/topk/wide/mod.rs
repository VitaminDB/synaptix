use std::sync::{Arc, OnceLock};

use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use parking_lot::Mutex;
use synaptix_core::error::{Result, SynaptixError};

use crate::runtime::compile::{compile_module, load_fn};

const BLOCK: u32 = 1024;
const MB_BLOCK: u32 = 256;
const MAX_SMALL_ROWS: usize = 16;
const BINS12: usize = 4096;
const CAND_CAP: usize = 16384;
const MAX_GRID: usize = 128;
const MAX_K_MB: u32 = 4096;

pub struct TopkWideKernels {
    _module: Arc<CudaModule>,
    f32: CudaFunction,
    mb_zero: CudaFunction,
    mb_hist12: CudaFunction,
    mb_thresh12: CudaFunction,
    mb_collect: CudaFunction,
    mb_select: CudaFunction,
    mb_hist_mid: CudaFunction,
    mb_thresh24: CudaFunction,
    mb_count_chunks: CudaFunction,
    mb_write_chunks: CudaFunction,
    hist: CudaSlice<u32>,
    meta: CudaSlice<u32>,
    cand_key: CudaSlice<u32>,
    cand_idx: CudaSlice<u32>,
    block_counts: CudaSlice<u32>,
    scratch_lock: Mutex<()>,
}

static CACHE: OnceLock<Mutex<Vec<(usize, Arc<TopkWideKernels>)>>> = OnceLock::new();

impl TopkWideKernels {
    pub fn for_context(ctx: &Arc<CudaContext>) -> Result<Arc<Self>> {
        let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
        let key = Arc::as_ptr(ctx) as usize;
        {
            let g = cache.lock();
            for (k, v) in g.iter() {
                if *k == key {
                    return Ok(v.clone());
                }
            }
        }
        let src = include_str!("topk_wide.cu");
        let module = compile_module(ctx, src, "topk_wide.cu")?;
        let s = ctx.default_stream();
        let alloc = |n: usize, tag: &str| {
            s.alloc_zeros::<u32>(n)
                .map_err(|e| SynaptixError::Cuda(format!("topk_wide alloc {tag}: {e:?}")))
        };
        let new = Arc::new(Self {
            f32: load_fn(&module, "topk_wide_f32")?,
            mb_zero: load_fn(&module, "topk_wide_mb_zero")?,
            mb_hist12: load_fn(&module, "topk_wide_mb_hist12")?,
            mb_thresh12: load_fn(&module, "topk_wide_mb_thresh12")?,
            mb_collect: load_fn(&module, "topk_wide_mb_collect")?,
            mb_select: load_fn(&module, "topk_wide_mb_select")?,
            mb_hist_mid: load_fn(&module, "topk_wide_mb_hist_mid")?,
            mb_thresh24: load_fn(&module, "topk_wide_mb_thresh24")?,
            mb_count_chunks: load_fn(&module, "topk_wide_mb_count_chunks")?,
            mb_write_chunks: load_fn(&module, "topk_wide_mb_write_chunks")?,
            hist: alloc(MAX_SMALL_ROWS * BINS12, "hist")?,
            meta: alloc(MAX_SMALL_ROWS * 8, "meta")?,
            cand_key: alloc(MAX_SMALL_ROWS * CAND_CAP, "cand_key")?,
            cand_idx: alloc(MAX_SMALL_ROWS * CAND_CAP, "cand_idx")?,
            block_counts: alloc(MAX_SMALL_ROWS * 2 * MAX_GRID, "block_counts")?,
            scratch_lock: Mutex::new(()),
            _module: module,
        });
        cache.lock().push((key, new.clone()));
        Ok(new)
    }
}

pub fn topk_wide_f32(
    kernels: &TopkWideKernels,
    stream: &Arc<CudaStream>,
    scores: &CudaSlice<u8>,
    valid: &CudaSlice<u8>,
    out: &mut CudaSlice<u8>,
    rows: u32,
    cols: u32,
    k: u32,
) -> Result<()> {
    if rows == 0 || k == 0 {
        return Ok(());
    }
    if k > cols {
        return Err(SynaptixError::Unsupported("topk_wide: k шире строки"));
    }
    if (rows as usize) <= MAX_SMALL_ROWS && cols > 4096 && k <= MAX_K_MB {
        let _guard = kernels.scratch_lock.lock();
        let g = (cols / 4096).clamp(16, 82);

        let mut b0 = stream.launch_builder(&kernels.mb_zero);
        b0.arg(&kernels.hist).arg(&kernels.meta).arg(&rows);
        unsafe {
            b0.launch(LaunchConfig { grid_dim: (rows, 1, 1), block_dim: (MB_BLOCK, 1, 1), shared_mem_bytes: 0 })
                .map_err(|e| SynaptixError::Cuda(format!("launch topk_wide_mb_zero: {e:?}")))?;
        }

        let mut b1 = stream.launch_builder(&kernels.mb_hist12);
        b1.arg(scores).arg(valid).arg(&mut *out).arg(&kernels.hist).arg(&rows).arg(&cols).arg(&k);
        unsafe {
            b1.launch(LaunchConfig { grid_dim: (g, rows, 1), block_dim: (MB_BLOCK, 1, 1), shared_mem_bytes: 0 })
                .map_err(|e| SynaptixError::Cuda(format!("launch topk_wide_mb_hist12: {e:?}")))?;
        }

        let mut b2 = stream.launch_builder(&kernels.mb_thresh12);
        b2.arg(valid).arg(&kernels.hist).arg(&kernels.meta).arg(&rows).arg(&cols).arg(&k);
        unsafe {
            b2.launch(LaunchConfig { grid_dim: (rows, 1, 1), block_dim: (MB_BLOCK, 1, 1), shared_mem_bytes: 0 })
                .map_err(|e| SynaptixError::Cuda(format!("launch topk_wide_mb_thresh12: {e:?}")))?;
        }

        let mut b3 = stream.launch_builder(&kernels.mb_collect);
        b3.arg(scores).arg(valid).arg(&kernels.meta).arg(&kernels.cand_key).arg(&kernels.cand_idx).arg(&rows).arg(&cols);
        unsafe {
            b3.launch(LaunchConfig { grid_dim: (g, rows, 1), block_dim: (MB_BLOCK, 1, 1), shared_mem_bytes: 0 })
                .map_err(|e| SynaptixError::Cuda(format!("launch topk_wide_mb_collect: {e:?}")))?;
        }

        let mut b4 = stream.launch_builder(&kernels.mb_select);
        b4.arg(&kernels.meta).arg(&kernels.cand_key).arg(&kernels.cand_idx).arg(&mut *out).arg(&rows).arg(&k);
        unsafe {
            b4.launch(LaunchConfig { grid_dim: (rows, 1, 1), block_dim: (BLOCK, 1, 1), shared_mem_bytes: 0 })
                .map_err(|e| SynaptixError::Cuda(format!("launch topk_wide_mb_select: {e:?}")))?;
        }

        let mut b5 = stream.launch_builder(&kernels.mb_hist_mid);
        b5.arg(scores).arg(valid).arg(&kernels.meta).arg(&kernels.hist).arg(&rows).arg(&cols);
        unsafe {
            b5.launch(LaunchConfig { grid_dim: (g, rows, 1), block_dim: (MB_BLOCK, 1, 1), shared_mem_bytes: 0 })
                .map_err(|e| SynaptixError::Cuda(format!("launch topk_wide_mb_hist_mid: {e:?}")))?;
        }

        let mut b6 = stream.launch_builder(&kernels.mb_thresh24);
        b6.arg(&kernels.hist).arg(&kernels.meta).arg(&rows).arg(&k);
        unsafe {
            b6.launch(LaunchConfig { grid_dim: (rows, 1, 1), block_dim: (MB_BLOCK, 1, 1), shared_mem_bytes: 0 })
                .map_err(|e| SynaptixError::Cuda(format!("launch topk_wide_mb_thresh24: {e:?}")))?;
        }

        let mut b7 = stream.launch_builder(&kernels.mb_count_chunks);
        b7.arg(scores).arg(valid).arg(&kernels.meta).arg(&kernels.block_counts).arg(&rows).arg(&cols);
        unsafe {
            b7.launch(LaunchConfig { grid_dim: (g, rows, 1), block_dim: (MB_BLOCK, 1, 1), shared_mem_bytes: 0 })
                .map_err(|e| SynaptixError::Cuda(format!("launch topk_wide_mb_count_chunks: {e:?}")))?;
        }

        let mut b8 = stream.launch_builder(&kernels.mb_write_chunks);
        b8.arg(scores).arg(valid).arg(&kernels.meta).arg(&kernels.block_counts).arg(&mut *out).arg(&rows).arg(&cols).arg(&k);
        unsafe {
            b8.launch(LaunchConfig { grid_dim: (g, rows, 1), block_dim: (MB_BLOCK, 1, 1), shared_mem_bytes: 0 })
                .map_err(|e| SynaptixError::Cuda(format!("launch topk_wide_mb_write_chunks: {e:?}")))?;
        }

        return Ok(());
    }

    let cfg = LaunchConfig {
        grid_dim: (rows, 1, 1),
        block_dim: (BLOCK, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut bld = stream.launch_builder(&kernels.f32);
    let recent: u32 = 0;
    bld.arg(scores).arg(valid).arg(out).arg(&rows).arg(&cols).arg(&k).arg(&recent);
    unsafe {
        bld.launch(cfg)
            .map_err(|e| SynaptixError::Cuda(format!("launch topk_wide: {e:?}")))?;
    }
    Ok(())
}
