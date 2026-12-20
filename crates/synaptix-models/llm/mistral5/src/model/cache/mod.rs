use synaptix_core::device::Device;
use synaptix_core::tensor::Tensor;

use crate::kern::{fe, R};

pub enum LayerState {
    Gdp { conv: Tensor, ssm: Tensor },
    Attn { k: Tensor, v: Tensor, ik: Option<Tensor> },
}

pub struct GdpSnapshot {
    pub len: usize,
    layers: Vec<(usize, Tensor, Tensor)>,
}

pub struct ModelCache {
    pub layers: Vec<LayerState>,
    pub ids: Vec<u32>,
    pub max_seq: usize,
}

impl ModelCache {
    pub fn seq_len(&self) -> usize {
        self.ids.len()
    }

    pub fn move_to(&mut self, dev: Device) -> R<()> {
        for l in &mut self.layers {
            match l {
                LayerState::Gdp { conv, ssm } => {
                    *conv = conv.to_device(dev).map_err(fe)?;
                    *ssm = ssm.to_device(dev).map_err(fe)?;
                }
                LayerState::Attn { k, v, ik } => {
                    *k = k.to_device(dev).map_err(fe)?;
                    *v = v.to_device(dev).map_err(fe)?;
                    if let Some(t) = ik {
                        *t = t.to_device(dev).map_err(fe)?;
                    }
                }
            }
        }
        Ok(())
    }

    pub fn snapshot(&self) -> R<GdpSnapshot> {
        let mut layers = Vec::new();
        for (i, l) in self.layers.iter().enumerate() {
            if let LayerState::Gdp { conv, ssm } = l {
                layers.push((i, conv.to_device(Device::Cpu).map_err(fe)?, ssm.to_device(Device::Cpu).map_err(fe)?));
            }
        }
        Ok(GdpSnapshot { len: self.ids.len(), layers })
    }

    pub fn restore(&mut self, s: &GdpSnapshot) -> R<()> {
        if s.len > self.ids.len() {
            return Err(fe(format!("снимок на {} токенов длиннее кэша ({})", s.len, self.ids.len())));
        }
        for (i, conv, ssm) in &s.layers {
            let Some(LayerState::Gdp { conv: c, ssm: m }) = self.layers.get_mut(*i) else {
                return Err(fe(format!("снимок: слой {i} не GDP")));
            };
            let dev = c.device();
            *c = conv.to_device(dev).map_err(fe)?;
            *m = ssm.to_device(dev).map_err(fe)?;
        }
        self.ids.truncate(s.len);
        Ok(())
    }

    pub fn device_bytes(&self) -> usize {
        let b = |t: &Tensor| t.dtype().bytes_for_numel(t.numel());
        self.layers
            .iter()
            .map(|l| match l {
                LayerState::Gdp { conv, ssm } => b(conv) + b(ssm),
                LayerState::Attn { k, v, ik } => b(k) + b(v) + ik.as_ref().map_or(0, b),
            })
            .sum()
    }
}
