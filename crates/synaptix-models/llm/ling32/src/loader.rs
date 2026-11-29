//! Загрузчик весов Ling-3.2-Air из `.syn`-бандла (MXFP8 плотные + NVFP4 стопки экспертов).

use std::path::Path;

use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::quant::QuantWeight;
use synaptix_core::tensor::Tensor;
use synaptix_io::weights::syn_bundle::SynBundleLoader;
use synaptix_io::weights::WeightLoader;
use synaptix_llm_common::expert_mirror::BundleStacks;
use synaptix_llm_common::{ModelError, QLinear};

use crate::config::Ling32Config;

#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    #[error("io: {0}")]
    Io(String),
    #[error("config: {0}")]
    Config(String),
    #[error("weights: {0}")]
    Weights(String),
}

pub struct Ling32Weights {
    pub bundle: SynBundleLoader,
    pub config: Ling32Config,
    pub tokenizer_json: Vec<u8>,
    pub chat_template: Option<String>,
}

impl Ling32Weights {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, LoadError> {
        let path = path.as_ref();
        let bundle = SynBundleLoader::open(path)
            .map_err(|e| LoadError::Io(format!("{}: {e}", path.display())))?;
        let cfg_bytes = bundle
            .read_file("config.json")
            .ok_or_else(|| LoadError::Io("в бандле нет config.json".into()))?;
        let config = Ling32Config::from_bytes(&cfg_bytes).map_err(LoadError::Config)?;
        let tokenizer_json = bundle.read_file("tokenizer.json").unwrap_or_default();
        let chat_template = bundle
            .read_file("chat_template.jinja")
            .and_then(|v| String::from_utf8(v).ok());
        Ok(Self { bundle, config, tokenizer_json, chat_template })
    }

    pub fn tensor(&self, name: &str, device: Device, dtype: DType) -> Result<Tensor, ModelError> {
        let t = self
            .bundle
            .load(name)
            .map_err(|e| ModelError::Load(format!("{name}: {e}")))?
            .to_device(device)
            .map_err(|e| ModelError::Load(format!("{name} to {device:?}: {e}")))?;
        if t.dtype() == dtype {
            Ok(t)
        } else {
            t.to_dtype(dtype)
                .map_err(|e| ModelError::Load(format!("{name} to {dtype:?}: {e}")))
        }
    }

    /// Загрузить линейный слой: если квантован (MXFP8/NVFP4) в `quant_manifest.json` —
    /// как [`QLinear::Quant`], иначе как плотный [`QLinear::Dense`].
    pub fn linear(&self, name: &str, device: Device, dense_dtype: DType) -> Result<QLinear, ModelError> {
        if let Some(res) = self.bundle.load_quant(name, device) {
            let qw: QuantWeight = res.map_err(|e| ModelError::Load(format!("{name} quant: {e}")))?;
            return Ok(QLinear::Quant(qw));
        }
        let w = self.tensor(name, device, dense_dtype)?;
        let lin = synaptix_nn::Linear::new(w, None)
            .map_err(|e| ModelError::Load(format!("{name} linear: {e}")))?;
        Ok(QLinear::Dense(lin))
    }

    pub fn stacks(&self) -> Ling32Stacks {
        Ling32Stacks {
            bundle: self.bundle.clone(),
            first_moe: self.config.text.first_k_dense_replace,
            layers: self.config.text.num_hidden_layers,
        }
    }
}

#[derive(Clone)]
pub struct Ling32Stacks {
    bundle: SynBundleLoader,
    first_moe: usize,
    layers: usize,
}

impl BundleStacks for Ling32Stacks {
    fn bundle(&self) -> &SynBundleLoader {
        &self.bundle
    }
    fn expert_layers(&self) -> usize {
        self.layers
    }
    fn stack_key(&self, layer: usize, name: &str) -> Option<String> {
        if layer >= self.first_moe && layer < self.layers {
            Some(format!("model.layers.{layer}.mlp.experts.{name}"))
        } else {
            None
        }
    }
}
