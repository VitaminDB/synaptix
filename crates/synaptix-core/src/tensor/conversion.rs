use std::sync::Arc;

use crate::device::Device;
use crate::dtype::SynaptixScalar;
use crate::error::{Result, SynaptixError};
use crate::tensor::Tensor;
use crate::tensor::layout::Layout;
use crate::tensor::storage::Storage;
use crate::tensor::storage::CpuBuf;

impl Tensor {
    pub fn to_device(&self, device: Device) -> Result<Self> {
        if self.device() == device {
            if crate::memory::host_mapped::vram_copy_enabled() {
                if let Some(storage) = vram_copy_of_mapped(&self.storage)? {
                    if !self.is_contiguous() || self.layout.offset() != 0 {
                        return Err(SynaptixError::Unsupported("копия в VRAM: вид на буфер в закреплённой RAM"));
                    }
                    return Ok(Tensor::from_parts(Arc::new(storage), self.layout.clone()));
                }
            }
            return Ok(self.clone());
        }
        if !self.is_contiguous() {
            return self.contiguous()?.to_device(device);
        }
        let n_bytes = self.dtype().bytes_for_numel(self.numel());
        let elem_bytes = size_helper::size_of_byte_block(self.dtype());
        let byte_offset = self.layout.offset() * elem_bytes;
        match (&*self.storage, device) {
            (Storage::Cpu(b), Device::Cuda(_ord)) => {
                {
                    // Вес-стрим (pin-mirror/offload-pinned активны) идёт через
                    // изолированный weights-пул + pinned-конвейер — тот же стек,
                    // что from_raw_slice (cuda_alloc_from_bytes). Прямой clone_htod
                    // раньше сыпал рой 5-50MB вес-аллокаций в default-пул и дробил
                    // его free-list до нераздаваемого решета (nvfp4-19s OOM).
                    let bytes = &b.as_bytes()[byte_offset..byte_offset + n_bytes];
                    let storage = crate::tensor::creation::cuda_alloc_from_bytes(device, bytes)?;
                    let layout = Layout::contiguous(self.shape().clone(), self.dtype());
                    Ok(Tensor::from_parts(Arc::new(storage), layout))
                }
            }
            (Storage::Cuda(b), Device::Cpu) => {
                {
                    if crate::device::cuda::graph_capturing() {
                        return Err(SynaptixError::Cuda("D2H (to_device Cpu) под захватом CUDA-графа запрещён".into()));
                    }
                    let stream = b.stream().clone();
                    // offload-выгрузка → pinned-конвейер (pageable dtoh 3-6GB/s
                    // жёг 5-8s на 24GB квант-блоков LTX host-stream).
                    let bytes: Vec<u8> = if let Some(h) =
                        crate::memory::host_mapped::host_bytes(b.device_address(), b.slice().len())
                    {
                        h
                    } else if crate::device::cuda::offload_pinned_enabled()
                        && b.slice().len() >= (4 << 20)
                    {
                        crate::device::cuda::pinned_dtoh(&stream, b.slice())?
                    } else {
                        stream
                            .clone_dtoh(b.slice())
                            .map_err(|e| SynaptixError::Cuda(format!("clone_dtoh: {e:?}")))?
                    };
                    let storage = Storage::Cpu(CpuBuf::from_vec(bytes));
                    let layout = Layout::contiguous(self.shape().clone(), self.dtype());
                    Ok(Tensor::from_parts(Arc::new(storage), layout))
                }
            }
            (Storage::Npu(_), _) => {
                let backend = crate::backend::registry::backend_for(self.device())?;
                let bytes = backend.download(&self.storage)?;
                let host = Tensor::from_parts(Arc::new(Storage::Cpu(CpuBuf::from_vec(bytes))), self.layout.clone());
                if device == Device::Cpu {
                    return Ok(host);
                }
                host.to_device(device)
            }
            (_, Device::Npu(_)) => {
                let host = self.to_device(Device::Cpu)?;
                let Storage::Cpu(b) = &*host.storage else { unreachable!() };
                let off = host.layout.offset() * elem_bytes;
                let storage = crate::backend::registry::backend_for(device)?
                    .upload(&b.as_bytes()[off..off + n_bytes], device)?;
                let layout = Layout::contiguous(self.shape().clone(), self.dtype());
                Ok(Tensor::from_parts(Arc::new(storage), layout))
            }
            _ => Err(SynaptixError::Unsupported("to_device: device combo")),
        }
    }
}

/// Буфер живёт в закреплённой RAM (zero-copy) — его копия в видеопамяти;
/// `None` — обычный буфер.
pub(crate) fn vram_copy_of_mapped(s: &Storage) -> Result<Option<Storage>> {
    let Storage::Cuda(b) = s else { return Ok(None) };
    let ord = b.ordinal();
    let stream = crate::device::cuda::alloc_stream(ord)?;
    match crate::memory::host_mapped::to_vram(&stream, b.device_address(), b.slice().len()) {
        Some(buf) => {
            let ctx = crate::device::cuda::get(ord)?;
            Ok(Some(Storage::Cuda(crate::tensor::storage::CudaBuf::new(ctx, stream, buf?, ord))))
        }
        None => Ok(None),
    }
}

/// Побайтовый перенос Storage между устройствами (для стриминга квант-весов:
/// packed/scales — сырые байты без dtype-семантики). CPU→CUDA идёт через
/// `cuda_alloc_from_bytes` → alloc-stream текущего потока + pinned staging
/// (если включён `set_offload_pinned`) — как offload-загрузка dense-весов.
pub(crate) fn storage_to_device(s: &Storage, device: Device) -> Result<Storage> {
    match (s, device) {
        (Storage::Cpu(b), Device::Cuda(_ord)) => {
            {
                crate::tensor::creation::cuda_alloc_from_bytes(device, b.as_bytes())
            }
        }
        (Storage::Cuda(b), Device::Cpu) => {
            {
                if crate::device::cuda::graph_capturing() {
                    return Err(SynaptixError::Cuda("D2H (storage_to_device Cpu) под захватом CUDA-графа запрещён".into()));
                }
                let bytes: Vec<u8> = if let Some(h) =
                    crate::memory::host_mapped::host_bytes(b.device_address(), b.slice().len())
                {
                    h
                } else if crate::device::cuda::offload_pinned_enabled()
                    && b.slice().len() >= (4 << 20)
                {
                    crate::device::cuda::pinned_dtoh(&b.stream().clone(), b.slice())?
                } else {
                    b.stream()
                        .clone_dtoh(b.slice())
                        .map_err(|e| SynaptixError::Cuda(format!("storage clone_dtoh: {e:?}")))?
                };
                Ok(Storage::Cpu(CpuBuf::from_vec(bytes)))
            }
        }
        (Storage::Npu(_), Device::Cpu) => {
            let bytes = crate::backend::registry::backend_for(s.device())?.download(s)?;
            Ok(Storage::Cpu(CpuBuf::from_vec(bytes)))
        }
        (Storage::Cpu(b), Device::Npu(_)) => crate::backend::registry::backend_for(device)?.upload(b.as_bytes(), device),
        _ => Err(SynaptixError::Unsupported("storage_to_device: device combo")),
    }
}

mod size_helper {
    use crate::dtype::DType;
    pub fn size_of_byte_block(dtype: DType) -> usize {
        match dtype {
            DType::F64 | DType::I64 => 8,
            DType::F32 | DType::U32 | DType::I32 => 4,
            DType::F16 | DType::BF16 => 2,
            DType::U8 | DType::MXFP6 | DType::MXFP8 | DType::Q8Row => 1,
            DType::NVFP4 => 1,
            DType::Sq { .. } | DType::Ggml(_) => 1,
        }
    }
}

impl Tensor {
    pub fn to_vec1<T: SynaptixScalar>(&self) -> Result<Vec<T>> {
        self.check_dtype::<T>()?;
        if self.rank() != 1 {
            return Err(SynaptixError::RankMismatch { expected: 1, got: self.rank() });
        }
        let host = self.to_host_typed::<T>()?;
        Ok(host)
    }

    pub fn to_vec2<T: SynaptixScalar>(&self) -> Result<Vec<Vec<T>>> {
        self.check_dtype::<T>()?;
        let (d0, d1) = self.dims2()?;
        let flat = self.to_host_typed::<T>()?;
        let mut out = Vec::with_capacity(d0);
        for i in 0..d0 {
            out.push(flat[i * d1..(i + 1) * d1].to_vec());
        }
        Ok(out)
    }

    pub fn to_vec3<T: SynaptixScalar>(&self) -> Result<Vec<Vec<Vec<T>>>> {
        self.check_dtype::<T>()?;
        let (d0, d1, d2) = self.dims3()?;
        let flat = self.to_host_typed::<T>()?;
        let mut out = Vec::with_capacity(d0);
        for i in 0..d0 {
            let mut row = Vec::with_capacity(d1);
            for j in 0..d1 {
                let base = (i * d1 + j) * d2;
                row.push(flat[base..base + d2].to_vec());
            }
            out.push(row);
        }
        Ok(out)
    }

    pub fn to_scalar<T: SynaptixScalar>(&self) -> Result<T> {
        self.check_dtype::<T>()?;
        if self.numel() != 1 {
            return Err(SynaptixError::ShapeMismatch {
                expected: vec![1],
                got: self.dims().to_vec(),
            });
        }
        let host = self.to_host_typed::<T>()?;
        Ok(host[0])
    }

    fn check_dtype<T: SynaptixScalar>(&self) -> Result<()> {
        if self.dtype() != T::DTYPE {
            return Err(SynaptixError::dtype_mismatch(T::DTYPE, self.dtype()));
        }
        Ok(())
    }

    fn to_host_typed<T: SynaptixScalar>(&self) -> Result<Vec<T>> {
        if !self.is_contiguous() {
            return Err(SynaptixError::NonContiguous);
        }
        let numel = self.numel();
        let elem_bytes = std::mem::size_of::<T>();
        let offset_bytes = self.layout.offset() * elem_bytes;
        match &*self.storage {
            Storage::Cpu(b) => {
                let bytes = &b.as_bytes()[offset_bytes..offset_bytes + numel * elem_bytes];
                Ok(bytemuck::cast_slice(bytes).to_vec())
            }
            Storage::Npu(_) => {
                let bytes = crate::backend::registry::backend_for(self.device())?.download(&self.storage)?;
                Ok(bytemuck::cast_slice(&bytes[offset_bytes..offset_bytes + numel * elem_bytes]).to_vec())
            }
            Storage::Cuda(b) => {
                {
                    if crate::device::cuda::graph_capturing() {
                        return Err(SynaptixError::Cuda("D2H (to_host_typed) под захватом CUDA-графа запрещён".into()));
                    }
                    let stream = b.stream.clone();
                    let bytes: Vec<u8> = stream
                        .clone_dtoh(&b.buf)
                        .map_err(|e| SynaptixError::Cuda(format!("clone_dtoh: {e:?}")))?;
                    let slice = &bytes[offset_bytes..offset_bytes + numel * elem_bytes];
                    Ok(bytemuck::cast_slice(slice).to_vec())
                }
            }
        }
    }
}
