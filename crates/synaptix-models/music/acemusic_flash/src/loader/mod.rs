use std::path::Path;

use synaptix_core::{device::Device, dtype::DType, tensor::quant::QuantWeight, tensor::Tensor};
use synaptix_io::weights::{syn_bundle::SynBundleLoader, WeightLoader};

use crate::{FlashError, R};

pub struct Comp {
    inner: SynBundleLoader,
    device: Device,
}

impl Comp {
    pub fn open(path: &Path, component: &str, device: Device) -> R<Self> {
        let inner = SynBundleLoader::open(path)
            .map_err(|e| FlashError::Load(format!("{}: {e}", path.display())))?
            .with_device(device)
            .with_component(component);
        Ok(Self { inner, device })
    }

    pub fn device(&self) -> Device {
        self.device
    }

    pub fn get(&self, name: &str, dtype: DType) -> R<Tensor> {
        self.inner
            .load_to(name, self.device, dtype)
            .map_err(|e| FlashError::Load(format!("tensor `{name}`: {e}")))
    }

    pub fn get_on(&self, name: &str, device: Device, dtype: DType) -> R<Tensor> {
        self.inner
            .load_to(name, device, dtype)
            .map_err(|e| FlashError::Load(format!("tensor `{name}`: {e}")))
    }

    pub fn prequant(&self, name: &str) -> Option<R<QuantWeight>> {
        self.inner
            .prequant(name, self.device)
            .map(|r| r.map_err(|e| FlashError::Load(format!("prequant `{name}`: {e}"))))
    }

    pub fn has(&self, name: &str) -> bool {
        self.inner.contains(name)
    }
}

pub fn read_file(path: &Path, name: &str) -> R<Vec<u8>> {
    let b = synaptix_bundle::Bundle::open(path).map_err(|e| FlashError::Load(e.to_string()))?;
    b.read_file(name)
        .map(|c| c.into_owned())
        .map_err(|e| FlashError::Load(format!("file `{name}`: {e}")))
}
