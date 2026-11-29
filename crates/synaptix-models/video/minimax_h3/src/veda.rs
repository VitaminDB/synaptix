//! Предиктор разреженного внимания Veda-Sparse (FP8 E4M3).
//!
//! Для каждого слоя `0..num_layers` держит на GPU проекции `proj_q`, `proj_k`
//! (`[H, 384, 128]` F8_E4M3) и по-головые масштабы `.__scale` (`[H]` F32).
//! Всего ~263 МБ VRAM на 50 слоёв. Включается через `SYN_H3_VEDA=<путь к .syn/.safetensors>`.

use std::cell::RefCell;
use std::path::Path;
use std::sync::Arc;

use cudarc::driver::DevicePtr;
use synaptix_core::{device::Device, dtype::DType, tensor::Tensor};
use synaptix_io::{SafetensorsLoader, WeightLoader};

use crate::H3Error;

struct LayerWeights {
    _pq: Tensor,
    _pqs: Tensor,
    _pk: Tensor,
    _pks: Tensor,
    ptrs: (u64, u64, u64, u64),
}

pub struct VedaPredictor {
    layers: Vec<LayerWeights>,
}

fn cuda_ptr(t: &Tensor) -> Result<u64, H3Error> {
    let cb = t
        .storage()
        .as_cuda()
        .ok_or_else(|| H3Error::Load("veda: тензор не на CUDA".into()))?;
    let (ptr, _sync) = cb.slice().device_ptr(cb.stream());
    Ok(ptr)
}

fn load_u8_raw(loader: &SafetensorsLoader, name: &str, device: Device) -> Result<Tensor, H3Error> {
    let (bytes, _, shape) = loader
        .raw_bytes(name)
        .ok_or_else(|| H3Error::Load(format!("veda: нет тензора {name}")))?;
    Ok(Tensor::from_raw_bytes(bytes.to_vec(), shape.to_vec(), DType::U8, device)?)
}

impl VedaPredictor {
    pub fn open(path: &Path, device: Device) -> Result<Self, H3Error> {
        let is_syn = path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("syn"));
        let loader = if is_syn {
            SafetensorsLoader::open_bundle(path, None)
        } else {
            SafetensorsLoader::open(path)
        }
        .map_err(|e| H3Error::Load(format!("veda {}: {e}", path.display())))?;

        let mut layers = Vec::with_capacity(50);
        for i in 0..64 {
            let pq_name = format!("layers.{i}.proj_q");
            if loader.raw_bytes(&pq_name).is_none() {
                break;
            }
            let pq = load_u8_raw(&loader, &pq_name, device)?;
            let pqs = loader
                .load_to(&format!("layers.{i}.proj_q.__scale"), device, DType::F32)
                .map_err(|e| H3Error::Load(format!("veda {i} pqs: {e}")))?;
            let pk = load_u8_raw(&loader, &format!("layers.{i}.proj_k"), device)?;
            let pks = loader
                .load_to(&format!("layers.{i}.proj_k.__scale"), device, DType::F32)
                .map_err(|e| H3Error::Load(format!("veda {i} pks: {e}")))?;
            let ptrs = (cuda_ptr(&pq)?, cuda_ptr(&pqs)?, cuda_ptr(&pk)?, cuda_ptr(&pks)?);
            layers.push(LayerWeights { _pq: pq, _pqs: pqs, _pk: pk, _pks: pks, ptrs });
        }
        if layers.is_empty() {
            return Err(H3Error::Load(format!("veda: в {} нет слоёв layers.N.proj_q", path.display())));
        }
        eprintln!("[h3] Veda-Sparse предиктор загружен: {} слоёв из {}", layers.len(), path.display());
        Ok(Self { layers })
    }

    /// Автопоиск предиктора Veda-Sparse рядом с моделью (без переменных окружения).
    ///
    /// Для `Ref2va` ищет `minimax-h3-r2va-veda.syn` / `minimax_h3_r2va_veda_preview_fp8.syn`
    /// в каталоге модели и в `../lora/h3/veda/`. Для `Fl2va` — `minimax-h3-fl2va-veda.syn`.
    /// Переменная `SYN_H3_VEDA` оставлена только как опциональное переопределение (`0`/`off` — выключить).
    pub fn auto_discover(
        model_path: &Path,
        variant: crate::config::H3Variant,
        device: Device,
    ) -> Option<Arc<Self>> {
        if let Ok(val) = std::env::var("SYN_H3_VEDA") {
            let val = val.trim();
            if matches!(val.to_lowercase().as_str(), "0" | "off" | "false") {
                return None;
            }
            if !val.is_empty() {
                let p = Path::new(val);
                if p.exists() {
                    return match Self::open(p, device) {
                        Ok(v) => Some(Arc::new(v)),
                        Err(e) => {
                            eprintln!("[h3] SYN_H3_VEDA: ошибка загрузки ({e}), откат на Sol");
                            None
                        }
                    };
                }
                eprintln!("[h3] SYN_H3_VEDA: файл не найден: {}", p.display());
            }
        }

        let dir = if model_path.is_file() { model_path.parent()? } else { model_path };
        let mut candidates: Vec<std::path::PathBuf> = Vec::new();
        match variant {
            crate::config::H3Variant::Ref2va => {
                candidates.push(dir.join("minimax-h3-r2va-veda.syn"));
                candidates.push(dir.join("minimax_h3_r2va_veda_preview_fp8.syn"));
                if let Some(parent) = dir.parent() {
                    candidates.push(
                        parent
                            .join("lora")
                            .join("h3")
                            .join("veda")
                            .join("minimax_h3_r2va_veda_preview_fp8.syn"),
                    );
                }
                candidates.push(dir.join("minimax_h3_r2va_veda_preview_fp8.safetensors"));
            }
            crate::config::H3Variant::Fl2va => {
                candidates.push(dir.join("minimax-h3-fl2va-veda.syn"));
            }
        }
        let path = candidates.into_iter().find(|p| p.is_file())?;
        match Self::open(&path, device) {
            Ok(v) => Some(Arc::new(v)),
            Err(e) => {
                eprintln!("[h3] Veda-Sparse ({}): ошибка загрузки ({e}), откат на Sol", path.display());
                None
            }
        }
    }

    pub fn layer_ptrs(&self, layer: usize) -> Option<(u64, u64, u64, u64)> {
        self.layers.get(layer).map(|l| l.ptrs)
    }
}

thread_local! {
    static ACTIVE: RefCell<Option<Arc<VedaPredictor>>> = const { RefCell::new(None) };
}

pub struct VedaGuard(Option<Arc<VedaPredictor>>);

impl VedaGuard {
    pub fn new(v: Option<Arc<VedaPredictor>>) -> Self {
        let prev = ACTIVE.with(|c| c.replace(v));
        Self(prev)
    }
}

impl Drop for VedaGuard {
    fn drop(&mut self) {
        ACTIVE.with(|c| {
            *c.borrow_mut() = self.0.take();
        });
    }
}

pub fn is_active() -> bool {
    ACTIVE.with(|c| c.borrow().is_some())
}

pub fn layer_ptrs(layer: usize) -> Option<(u64, u64, u64, u64)> {
    ACTIVE.with(|c| c.borrow().as_ref().and_then(|v| v.layer_ptrs(layer)))
}
