//! Загрузчик весов GPT-OSS из `.syn`-бандла (с нативными `ggml:mxfp4` экспертами).

use std::path::Path;

use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;
use synaptix_io::weights::syn_bundle::SynBundleLoader;
use synaptix_io::weights::WeightLoader;
use synaptix_llm_common::expert_mirror::BundleStacks;
use synaptix_llm_common::ModelError;

use crate::config::GptOssConfig;

#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    #[error("io: {0}")]
    Io(String),
    #[error("config: {0}")]
    Config(String),
    #[error("weights: {0}")]
    Weights(String),
}

pub struct GptOssWeights {
    pub bundle: SynBundleLoader,
    pub config: GptOssConfig,
    pub tokenizer_json: Vec<u8>,
    pub chat_template: Option<String>,
}

impl GptOssWeights {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, LoadError> {
        let path = path.as_ref();
        let bundle = SynBundleLoader::open(path)
            .map_err(|e| LoadError::Io(format!("{}: {e}", path.display())))?;
        let cfg_bytes = bundle
            .read_file("config.json")
            .ok_or_else(|| LoadError::Io("в бандле нет config.json".into()))?;
        let config = GptOssConfig::from_bytes(&cfg_bytes).map_err(LoadError::Config)?;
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

    pub fn stacks(&self) -> GptOssStacks {
        GptOssStacks {
            bundle: self.bundle.clone(),
            layers: self.config.num_hidden_layers,
        }
    }
}

#[derive(Clone)]
pub struct GptOssStacks {
    bundle: SynBundleLoader,
    layers: usize,
}

impl BundleStacks for GptOssStacks {
    fn bundle(&self) -> &SynBundleLoader {
        &self.bundle
    }
    fn expert_layers(&self) -> usize {
        self.layers
    }
    fn stack_key(&self, layer: usize, name: &str) -> Option<String> {
        if layer < self.layers {
            Some(format!("model.layers.{layer}.mlp.experts.{name}"))
        } else {
            None
        }
    }
}
