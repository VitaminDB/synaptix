//! Источник весов: `.syn`-бандл (эксперты при сборке сведены в стопки
//! `mlp.experts.{gate_up_proj,down_proj}`). Имена HF оставлены как есть;
//! общему MoE-слою нужен `mlp.shared_expert.*`, у DeepSeek-V2 это
//! `mlp.shared_experts.*` — имя переводится здесь.

use std::path::Path;

use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::quant::QuantWeight;
use synaptix_core::tensor::Tensor;
use synaptix_io::weights::syn_bundle::SynBundleLoader;
use synaptix_io::weights::WeightLoader;
use synaptix_llm_common::{ModelError, WeightSource};

use crate::encoder::EncoderWeights;
use crate::UsvgError;

pub struct UsvgWeights {
    pub loader: SynBundleLoader,
}

fn map_key(key: &str) -> std::borrow::Cow<'_, str> {
    if key.contains(".mlp.shared_expert.") {
        std::borrow::Cow::Owned(key.replace(".mlp.shared_expert.", ".mlp.shared_experts."))
    } else {
        std::borrow::Cow::Borrowed(key)
    }
}

impl UsvgWeights {
    pub fn open(path: &Path, device: Device) -> Result<Self, UsvgError> {
        if !synaptix_io::weights::is_model_file(path) {
            return Err(UsvgError::Load(format!(
                "{}: нужен .syn-бандл (synaptix convert <HF-каталог> model.syn --arch unlimited_svg)",
                path.display()
            )));
        }
        let loader = SynBundleLoader::open(path).map_err(|e| UsvgError::Load(e.to_string()))?.with_device(device);
        Ok(Self { loader })
    }

    pub fn file(&self, name: &str) -> Option<Vec<u8>> {
        self.loader.read_file(name)
    }
}

impl EncoderWeights for UsvgWeights {
    fn get(&self, key: &str, device: Device, dtype: DType) -> Result<Tensor, UsvgError> {
        self.loader.load_to(key, device, dtype).map_err(|e| UsvgError::Load(format!("{key}: {e}")))
    }
}

impl WeightSource for UsvgWeights {
    fn tensor(&self, key: &str, device: Device, dtype: DType) -> Result<Tensor, ModelError> {
        let k = map_key(key);
        self.loader.load_to(&k, device, dtype).map_err(|e| ModelError::Load(format!("load '{k}': {e}")))
    }

    fn contains(&self, key: &str) -> bool {
        let k = map_key(key);
        self.loader.contains(&k) || self.loader.quant_dims(&k).is_some()
    }

    fn quant(&self, key: &str, device: Device) -> Option<Result<QuantWeight, ModelError>> {
        let k = map_key(key);
        self.loader.load_quant(&k, device).map(|r| r.map_err(|e| ModelError::Load(e.to_string())))
    }

    fn quant_stack(&self, key: &str, device: Device) -> Option<Result<Vec<QuantWeight>, ModelError>> {
        let k = map_key(key);
        self.loader.load_quant_stack(&k, device).map(|r| r.map_err(|e| ModelError::Load(e.to_string())))
    }
}
