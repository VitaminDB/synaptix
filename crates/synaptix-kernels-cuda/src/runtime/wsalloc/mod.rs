use std::sync::Arc;

use cudarc::driver::sys::CUresult;
use cudarc::driver::{CudaSlice, CudaStream, DeviceRepr, DriverError, ValidAsZeroBits};

const RETRIES: u32 = 5;

fn is_oom(e: &DriverError) -> bool {
    matches!(e.0, CUresult::CUDA_ERROR_OUT_OF_MEMORY)
}

fn trace(bytes: usize) {
    if bytes >= synaptix_core::memory::cuda_pool::trace_alloc_min() {
        eprintln!("[TRACE_WS_ALLOC] {bytes}");
    }
}

fn reclaim(ordinal: usize, attempt: u32, want: usize) {
    if attempt > 0 {
        std::thread::sleep(std::time::Duration::from_millis(50 * attempt as u64));
        let ask = want.max(MIN_RECLAIM).saturating_mul(attempt as usize);
        synaptix_core::memory::reclaim::reclaim(
            synaptix_core::device::Device::Cuda(ordinal),
            ask,
        );
    }
    let _ = synaptix_core::device::cuda::synchronize_all(ordinal);
    let _ = synaptix_core::memory::cuda_pool::trim_pools_on_oom(ordinal);
}

const MIN_RECLAIM: usize = 512 * 1024 * 1024;

fn report_oom(ordinal: usize, what: &str, bytes: usize) {
    let (free, total) = synaptix_core::device::cuda::mem_info(ordinal).unwrap_or((0, 0));
    let (rsv, used) =
        synaptix_core::memory::cuda_pool::cuda_mempool_stats(ordinal).unwrap_or((0, 0));
    let (wrsv, wused) =
        synaptix_core::device::cuda::weights_pool_stats(ordinal).unwrap_or((0, 0));
    let gb = |x: f64| x / 1e9;
    eprintln!(
        "[WS_OOM] {what}({bytes} B) live={:.2}GB free={:.2}GB total={:.2}GB \
         pool_rsv={:.2}GB pool_used={:.2}GB weights_rsv={:.2}GB weights_used={:.2}GB",
        gb(synaptix_core::memory::cuda_pool::cuda_allocated_bytes() as f64),
        gb(free as f64),
        gb(total as f64),
        gb(rsv as f64),
        gb(used as f64),
        gb(wrsv as f64),
        gb(wused as f64)
    );
    for (sz, count) in synaptix_core::memory::cuda_pool::live_alloc_top(12) {
        eprintln!("[WS_OOM_TOP] {sz:>12} B \u{00d7} {count} = {:.2}GB", gb(sz as f64 * count as f64));
    }
}

pub trait WsAlloc {
    fn ws_alloc_zeros<T: DeviceRepr + ValidAsZeroBits>(
        &self,
        len: usize,
    ) -> Result<CudaSlice<T>, DriverError>;

    unsafe fn ws_alloc<T: DeviceRepr>(&self, len: usize) -> Result<CudaSlice<T>, DriverError>;

    fn cache_alloc_zeros<T: DeviceRepr + ValidAsZeroBits>(
        &self,
        len: usize,
    ) -> Result<CudaSlice<T>, DriverError>;

    unsafe fn cache_alloc_uninit<T: DeviceRepr>(
        &self,
        len: usize,
    ) -> Result<CudaSlice<T>, DriverError>;
}

impl WsAlloc for Arc<CudaStream> {
    fn ws_alloc_zeros<T: DeviceRepr + ValidAsZeroBits>(
        &self,
        len: usize,
    ) -> Result<CudaSlice<T>, DriverError> {
        trace(len * std::mem::size_of::<T>());
        let first = match synaptix_core::device::cuda::alloc_act_zeros::<T>(self, len) {
            Ok(b) => return Ok(b),
            Err(e) if is_oom(&e) => e,
            Err(e) => return Err(e),
        };
        let ord = self.context().ordinal();
        for attempt in 0..RETRIES {
            reclaim(ord, attempt, len * std::mem::size_of::<T>());
            if let Ok(b) = synaptix_core::device::cuda::alloc_act_zeros::<T>(self, len) {
                return Ok(b);
            }
        }
        report_oom(ord, "ws_alloc_zeros", len * std::mem::size_of::<T>());
        Err(first)
    }

    fn cache_alloc_zeros<T: DeviceRepr + ValidAsZeroBits>(
        &self,
        len: usize,
    ) -> Result<CudaSlice<T>, DriverError> {
        trace(len * std::mem::size_of::<T>());
        let first = match synaptix_core::device::cuda::alloc_cache_zeros::<T>(self, len) {
            Ok(b) => return Ok(b),
            Err(e) if is_oom(&e) => e,
            Err(e) => return Err(e),
        };
        let ord = self.context().ordinal();
        for attempt in 0..RETRIES {
            reclaim(ord, attempt, len * std::mem::size_of::<T>());
            if let Ok(b) = synaptix_core::device::cuda::alloc_cache_zeros::<T>(self, len) {
                return Ok(b);
            }
        }
        report_oom(ord, "cache_alloc_zeros", len * std::mem::size_of::<T>());
        Err(first)
    }

    unsafe fn cache_alloc_uninit<T: DeviceRepr>(
        &self,
        len: usize,
    ) -> Result<CudaSlice<T>, DriverError> {
        trace(len * std::mem::size_of::<T>());
        let first = match unsafe { synaptix_core::device::cuda::alloc_cache_uninit::<T>(self, len) }
        {
            Ok(b) => return Ok(b),
            Err(e) if is_oom(&e) => e,
            Err(e) => return Err(e),
        };
        let ord = self.context().ordinal();
        for attempt in 0..RETRIES {
            reclaim(ord, attempt, len * std::mem::size_of::<T>());
            if let Ok(b) = unsafe { synaptix_core::device::cuda::alloc_cache_uninit::<T>(self, len) }
            {
                return Ok(b);
            }
        }
        report_oom(ord, "cache_alloc_uninit", len * std::mem::size_of::<T>());
        Err(first)
    }

    unsafe fn ws_alloc<T: DeviceRepr>(&self, len: usize) -> Result<CudaSlice<T>, DriverError> {
        trace(len * std::mem::size_of::<T>());
        let first = match unsafe { synaptix_core::device::cuda::alloc_act_uninit::<T>(self, len) } {
            Ok(b) => return Ok(b),
            Err(e) if is_oom(&e) => e,
            Err(e) => return Err(e),
        };
        let ord = self.context().ordinal();
        for attempt in 0..RETRIES {
            reclaim(ord, attempt, len * std::mem::size_of::<T>());
            if let Ok(b) = unsafe { synaptix_core::device::cuda::alloc_act_uninit::<T>(self, len) } {
                return Ok(b);
            }
        }
        report_oom(ord, "ws_alloc", len * std::mem::size_of::<T>());
        Err(first)
    }
}

pub struct WsBuf<T> {
    buf: Option<CudaSlice<T>>,
}

impl<T> Default for WsBuf<T> {
    fn default() -> Self {
        Self { buf: None }
    }
}

impl<T: DeviceRepr + ValidAsZeroBits> WsBuf<T> {

    pub fn fit_zeros(
        &mut self,
        stream: &Arc<CudaStream>,
        len: usize,
    ) -> Result<&mut CudaSlice<T>, DriverError> {
        let need = len.max(1);
        let grow = match &self.buf {
            Some(b) => b.len() != need,
            None => true,
        };
        if grow {

            self.buf = None;
            self.buf = Some(stream.cache_alloc_zeros::<T>(need)?);
            return Ok(self.buf.as_mut().unwrap());
        }
        let buf = self.buf.as_mut().unwrap();
        stream.memset_zeros(buf)?;
        Ok(buf)
    }

    pub fn fit(
        &mut self,
        stream: &Arc<CudaStream>,
        len: usize,
    ) -> Result<&mut CudaSlice<T>, DriverError> {
        let need = len.max(1);
        if self.buf.as_ref().is_some_and(|b| b.len() == need) {
            return Ok(self.buf.as_mut().unwrap());
        }
        self.fit_zeros(stream, len)
    }

    pub fn fit_or_zero(
        &mut self,
        zero: bool,
        stream: &Arc<CudaStream>,
        len: usize,
    ) -> Result<&mut CudaSlice<T>, DriverError> {
        if zero { self.fit_zeros(stream, len) } else { self.fit(stream, len) }
    }

    pub fn bytes(&self) -> usize {
        self.buf.as_ref().map(|b| b.len() * std::mem::size_of::<T>()).unwrap_or(0)
    }

    pub fn release(&mut self) -> usize {
        let n = self.bytes();
        self.buf = None;
        n
    }
}
