//! Веса Mistral 5 из `.syn`-бандла ([`crate::convert`]). Имена — блочные
//! (`model.layers.<блок>.…`), MXFP8 и стопки экспертов — по манифесту квантов.

use std::path::Path;

use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::quant::QuantWeight;
use synaptix_core::tensor::Tensor;
use synaptix_io::weights::syn_bundle::SynBundleLoader;
use synaptix_io::weights::WeightLoader;
use synaptix_llm_common::ModelError;

use crate::config::{Ffn, Mistral5Config};

#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    #[error("io: {0}")]
    Io(String),
    #[error("config: {0}")]
    Config(String),
}

pub struct Mistral5Weights {
    pub bundle: SynBundleLoader,
    pub config: Mistral5Config,
    pub tokenizer_json: Vec<u8>,
    pub chat_template: Option<String>,
}

fn werr(name: &str, e: impl std::fmt::Display) -> ModelError {
    ModelError::Load(format!("{name}: {e}"))
}

impl Mistral5Weights {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, LoadError> {
        let path = path.as_ref();
        let bundle = SynBundleLoader::open(path).map_err(|e| LoadError::Io(format!("{}: {e}", path.display())))?;
        let params = bundle.read_file("params.json").or_else(|| bundle.read_file("config.json")).ok_or_else(|| LoadError::Io("нет params.json".into()))?;
        let config = Mistral5Config::from_bytes(&params).map_err(LoadError::Config)?;
        Ok(Self {
            tokenizer_json: bundle.read_file("tokenizer.json").unwrap_or_default(),
            chat_template: bundle.read_file("chat_template.jinja").and_then(|v| String::from_utf8(v).ok()),
            bundle,
            config,
        })
    }

    /// Тензор в F32 на хосте.
    pub fn host_f32(&self, name: &str) -> Result<Vec<f32>, ModelError> {
        let t = synaptix_llm_common::WeightSource::tensor(self, name, Device::Cpu, DType::F32)?;
        t.flatten_all().and_then(|t| t.to_vec1::<f32>()).map_err(|e| werr(name, e))
    }

    /// Стопки экспертов по блокам (у блока без MoE — `None`).
    pub fn expert_stacks(&self) -> synaptix_llm_common::expert_mirror::ExpertStacks {
        let prefixes = self.config.blocks.iter().enumerate().map(|(b, blk)| (blk.ffn == Ffn::Moe).then(|| format!("model.layers.{b}.mlp")));
        synaptix_llm_common::expert_mirror::ExpertStacks::from_prefixes(self.bundle.clone(), prefixes)
    }
}

impl synaptix_llm_common::WeightSource for Mistral5Weights {
    fn bundle_loader(&self) -> Option<SynBundleLoader> {
        Some(self.bundle.clone())
    }

    fn tensor(&self, key: &str, device: Device, dtype: DType) -> Result<Tensor, ModelError> {
        self.bundle.load_to(key, device, dtype).map_err(|e| werr(key, e))
    }

    fn contains(&self, key: &str) -> bool {
        self.bundle.contains(key)
    }

    fn quant(&self, key: &str, device: Device) -> Option<Result<QuantWeight, ModelError>> {
        let r = self.bundle.load_quant(key, device)?;
        Some(r.map_err(|e| werr(key, e)))
    }

    fn quant_stack(&self, key: &str, device: Device) -> Option<Result<Vec<QuantWeight>, ModelError>> {
        let r = self.bundle.load_quant_stack(key, device)?;
        Some(r.map_err(|e| werr(key, e)))
    }
}
