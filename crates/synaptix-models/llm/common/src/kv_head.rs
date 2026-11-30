//! Единый интерфейс и бинарный формат сериализации «головы» KV-сессии для всех LLM-архитектур.
//!
//! Позволяет любой архитектуре (плотные трансформеры `Plain`, `GPT-OSS`, гибриды `Ling-3.2`,
//! `Qwen4Exp`, `Hybrid` и т.д.) экспортировать состояние префикс-кэша на хост / диск и
//! восстанавливать его после полной выгрузки модели с карты без дублирования кодеков.

use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;

use crate::ModelError;

const MAGIC: &[u8; 8] = b"SYNKVH2\0";

fn fe(e: impl std::fmt::Display) -> ModelError {
    ModelError::Forward(e.to_string())
}

fn dtype_tag(dt: DType) -> Result<u8, ModelError> {
    match dt {
        DType::F32 => Ok(1),
        DType::BF16 => Ok(2),
        DType::F16 => Ok(3),
        DType::U8 => Ok(4),
        DType::I32 => Ok(5),
        DType::U32 => Ok(6),
        o => Err(ModelError::Forward(format!("kv_head: неподдерживаемый dtype {o:?}"))),
    }
}

fn tag_dtype(tag: u8) -> Result<DType, ModelError> {
    match tag {
        1 => Ok(DType::F32),
        2 => Ok(DType::BF16),
        3 => Ok(DType::F16),
        4 => Ok(DType::U8),
        5 => Ok(DType::I32),
        6 => Ok(DType::U32),
        o => Err(ModelError::Forward(format!("kv_head: неизвестный тег dtype {o}"))),
    }
}

/// Именованный тензор состояния кэша на хосте (little-endian байты + форма + тип).
#[derive(Clone, Debug)]
pub struct TensorBlob {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

impl TensorBlob {
    /// Снять копию тензора на CPU в сырой буфер байт.
    pub fn from_tensor(name: impl Into<String>, t: &Tensor) -> Result<Self, ModelError> {
        let dtype = t.dtype();
        let _ = dtype_tag(dtype)?;
        let shape = t.dims().to_vec();
        let cpu = t.to_device(Device::Cpu).map_err(fe)?.contiguous().map_err(fe)?;
        let flat = cpu.flatten_all().map_err(fe)?;
        let data = match dtype {
            DType::F32 => {
                let v = flat.to_vec1::<f32>().map_err(fe)?;
                let mut out = Vec::with_capacity(v.len() * 4);
                for x in v {
                    out.extend_from_slice(&x.to_le_bytes());
                }
                out
            }
            DType::BF16 => {
                let v = flat.to_vec1::<half::bf16>().map_err(fe)?;
                let mut out = Vec::with_capacity(v.len() * 2);
                for x in v {
                    out.extend_from_slice(&x.to_bits().to_le_bytes());
                }
                out
            }
            DType::F16 => {
                let v = flat.to_vec1::<half::f16>().map_err(fe)?;
                let mut out = Vec::with_capacity(v.len() * 2);
                for x in v {
                    out.extend_from_slice(&x.to_bits().to_le_bytes());
                }
                out
            }
            DType::U8 => flat.to_vec1::<u8>().map_err(fe)?,
            DType::I32 => {
                let v = flat.to_vec1::<i32>().map_err(fe)?;
                let mut out = Vec::with_capacity(v.len() * 4);
                for x in v {
                    out.extend_from_slice(&x.to_le_bytes());
                }
                out
            }
            DType::U32 => {
                let v = flat.to_vec1::<u32>().map_err(fe)?;
                let mut out = Vec::with_capacity(v.len() * 4);
                for x in v {
                    out.extend_from_slice(&x.to_le_bytes());
                }
                out
            }
            o => return Err(ModelError::Forward(format!("kv_head: неподдерживаемый dtype {o:?}"))),
        };
        Ok(Self { name: name.into(), dtype, shape, data })
    }

    /// Восстановить тензор на указанном устройстве `dev`.
    pub fn to_tensor(&self, dev: Device) -> Result<Tensor, ModelError> {
        let n: usize = self.shape.iter().product();
        let bad_len = || ModelError::Forward(format!("kv_head {}: неверный размер буфера", self.name));
        match self.dtype {
            DType::F32 => {
                if self.data.len() != n * 4 {
                    return Err(bad_len());
                }
                let v: Vec<f32> = self.data.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                Tensor::from_slice(&v, self.shape.as_slice(), dev).map_err(fe)
            }
            DType::BF16 => {
                if self.data.len() != n * 2 {
                    return Err(bad_len());
                }
                let v: Vec<half::bf16> = self.data.chunks_exact(2).map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]]))).collect();
                Tensor::from_slice(&v, self.shape.as_slice(), dev).map_err(fe)
            }
            DType::F16 => {
                if self.data.len() != n * 2 {
                    return Err(bad_len());
                }
                let v: Vec<half::f16> = self.data.chunks_exact(2).map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]]))).collect();
                Tensor::from_slice(&v, self.shape.as_slice(), dev).map_err(fe)
            }
            DType::U8 => {
                if self.data.len() != n {
                    return Err(bad_len());
                }
                Tensor::from_slice(&self.data, self.shape.as_slice(), dev).map_err(fe)
            }
            DType::I32 => {
                if self.data.len() != n * 4 {
                    return Err(bad_len());
                }
                let v: Vec<i32> = self.data.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
                Tensor::from_slice(&v, self.shape.as_slice(), dev).map_err(fe)
            }
            DType::U32 => {
                if self.data.len() != n * 4 {
                    return Err(bad_len());
                }
                let v: Vec<u32> = self.data.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
                Tensor::from_slice(&v, self.shape.as_slice(), dev).map_err(fe)
            }
            o => Err(ModelError::Forward(format!("kv_head: неподдерживаемый dtype {o:?}"))),
        }
    }
}

/// Единый сериализуемый контейнер головы KV-сессии для любой архитектуры.
#[derive(Clone, Debug)]
pub struct KvHeadBundle {
    pub arch: String,
    pub ids: Vec<u32>,
    pub tensors: Vec<TensorBlob>,
}

impl KvHeadBundle {
    pub fn new(arch: impl Into<String>, ids: Vec<u32>, tensors: Vec<TensorBlob>) -> Self {
        Self { arch: arch.into(), ids, tensors }
    }

    /// Примерный объём в памяти (и на диске), байт.
    pub fn bytes(&self) -> usize {
        self.arch.len()
            + self.ids.len() * 4
            + self.tensors.iter().map(|t| t.name.len() + t.data.len() + t.shape.len() * 8 + 16).sum::<usize>()
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorBlob> {
        self.tensors.iter().find(|t| t.name == name)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.bytes() + 64);
        out.extend_from_slice(MAGIC);
        let ab = self.arch.as_bytes();
        out.extend_from_slice(&(ab.len() as u32).to_le_bytes());
        out.extend_from_slice(ab);
        out.extend_from_slice(&(self.ids.len() as u64).to_le_bytes());
        for &id in &self.ids {
            out.extend_from_slice(&id.to_le_bytes());
        }
        out.extend_from_slice(&(self.tensors.len() as u32).to_le_bytes());
        for t in &self.tensors {
            let nb = t.name.as_bytes();
            out.extend_from_slice(&(nb.len() as u32).to_le_bytes());
            out.extend_from_slice(nb);
            out.push(dtype_tag(t.dtype).unwrap_or(0));
            out.extend_from_slice(&(t.shape.len() as u32).to_le_bytes());
            for &d in &t.shape {
                out.extend_from_slice(&(d as u64).to_le_bytes());
            }
            out.extend_from_slice(&(t.data.len() as u64).to_le_bytes());
            out.extend_from_slice(&t.data);
        }
        out
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self, ModelError> {
        let bad = || ModelError::Forward("kv_head: повреждён формат SYNKVH2".into());
        let mut p = b.strip_prefix(MAGIC.as_slice()).ok_or_else(bad)?;
        let take_u8 = |p: &mut &[u8]| -> Result<u8, ModelError> {
            let (h, t) = p.split_at_checked(1).ok_or_else(bad)?;
            *p = t;
            Ok(h[0])
        };
        let take_u32 = |p: &mut &[u8]| -> Result<u32, ModelError> {
            let (h, t) = p.split_at_checked(4).ok_or_else(bad)?;
            *p = t;
            Ok(u32::from_le_bytes(h.try_into().unwrap()))
        };
        let take_u64 = |p: &mut &[u8]| -> Result<u64, ModelError> {
            let (h, t) = p.split_at_checked(8).ok_or_else(bad)?;
            *p = t;
            Ok(u64::from_le_bytes(h.try_into().unwrap()))
        };
        let take_slice = |p: &mut &[u8], n: usize| -> Result<Vec<u8>, ModelError> {
            let (h, t) = p.split_at_checked(n).ok_or_else(bad)?;
            *p = t;
            Ok(h.to_vec())
        };

        let arch_len = take_u32(&mut p)? as usize;
        let arch = String::from_utf8(take_slice(&mut p, arch_len)?).map_err(|_| bad())?;
        let n_ids = take_u64(&mut p)? as usize;
        let ids_bytes = take_slice(&mut p, n_ids.checked_mul(4).ok_or_else(bad)?)?;
        let ids: Vec<u32> = ids_bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let n_tensors = take_u32(&mut p)? as usize;
        let mut tensors = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let nlen = take_u32(&mut p)? as usize;
            let name = String::from_utf8(take_slice(&mut p, nlen)?).map_err(|_| bad())?;
            let dtype = tag_dtype(take_u8(&mut p)?)?;
            let ndim = take_u32(&mut p)? as usize;
            let mut shape = Vec::with_capacity(ndim);
            for _ in 0..ndim {
                shape.push(take_u64(&mut p)? as usize);
            }
            let dlen = take_u64(&mut p)? as usize;
            let data = take_slice(&mut p, dlen)?;
            tensors.push(TensorBlob { name, dtype, shape, data });
        }
        Ok(Self { arch, ids, tensors })
    }
}

/// Общий интерфейс экспорта головы KV-сессии.
pub trait KvHeadSession {
    fn export_kv_head(&self) -> Result<Option<KvHeadBundle>, ModelError>;
}

/// Общий интерфейс импорта головы KV-сессии в новую сессию пайплайна.
pub trait KvHeadPipeline {
    type Session;
    fn import_kv_head(&self, head: &KvHeadBundle, max_seq: usize) -> Result<Option<Self::Session>, ModelError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_bundle_all_dtypes() {
        let t_f32 = Tensor::from_slice(&[1.25f32, -2.5, 0.0, 42.0], &[2, 2], Device::Cpu).unwrap();
        let t_bf16 = Tensor::from_slice(&[half::bf16::from_f32(3.5), half::bf16::from_f32(-1.25)], &[1, 2], Device::Cpu).unwrap();
        let t_u8 = Tensor::from_slice(&[7u8, 8, 9], &[3], Device::Cpu).unwrap();
        let b = KvHeadBundle::new(
            "test_arch",
            vec![10, 20, 30],
            vec![
                TensorBlob::from_tensor("s.0", &t_f32).unwrap(),
                TensorBlob::from_tensor("kv.0", &t_bf16).unwrap(),
                TensorBlob::from_tensor("q.0", &t_u8).unwrap(),
            ],
        );
        let raw = b.to_bytes();
        let b2 = KvHeadBundle::from_bytes(&raw).unwrap();
        assert_eq!(b2.arch, "test_arch");
        assert_eq!(b2.ids, vec![10, 20, 30]);
        assert_eq!(b2.tensors.len(), 3);
        let r_f32 = b2.tensor("s.0").unwrap().to_tensor(Device::Cpu).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(r_f32, vec![1.25f32, -2.5, 0.0, 42.0]);
        let r_bf16 = b2.tensor("kv.0").unwrap().to_tensor(Device::Cpu).unwrap().flatten_all().unwrap().to_vec1::<half::bf16>().unwrap();
        assert_eq!(r_bf16[0].to_f32(), 3.5);
        assert_eq!(r_bf16[1].to_f32(), -1.25);
        let r_u8 = b2.tensor("q.0").unwrap().to_tensor(Device::Cpu).unwrap().to_vec1::<u8>().unwrap();
        assert_eq!(r_u8, vec![7u8, 8, 9]);
    }
}
