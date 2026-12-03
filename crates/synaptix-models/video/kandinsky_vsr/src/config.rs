//! Конфиги Kandinsky 6 Video SR: `transformer/config.json` (исходный формат
//! Kandinsky: `attention_params`, `sr_params`), `vae/config.json`,
//! `scheduler/scheduler_config.json`. Отсутствующее берётся из умолчаний
//! diffusers `Kandinsky6SRTransformer3DModel`.

use serde_json::Value;

use crate::{KandinskyVsrError, Result};

#[derive(Debug, Clone)]
pub struct DitConfig {
    pub model_dim: usize,
    pub ff_dim: usize,
    pub num_blocks: usize,
    pub axes_dims: [usize; 3],
    pub in_dim: usize,
    pub out_dim: usize,
    pub time_dim: usize,
    /// Делители позиций RoPE по осям (t, h, w).
    pub rope_scale: [f32; 3],
    pub nabla_threshold: f32,
    /// Полные (нечётные) размеры окна STA в блоках (t, h, w).
    pub nabla_window: [usize; 3],
    /// Размеры плиток в пикселях выхода (h, w), на которых училась модель.
    pub tile_sizes: Vec<(usize, usize)>,
}

impl DitConfig {
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        let v: Value = serde_json::from_slice(bytes).map_err(|e| KandinskyVsrError::Config(format!("transformer/config.json: {e}")))?;
        let u = |k: &str, d: usize| v.get(k).and_then(Value::as_u64).map(|x| x as usize).unwrap_or(d);
        let axes = v.get("axes_dims").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_u64).map(|x| x as usize).collect::<Vec<_>>()).unwrap_or_else(|| vec![16, 24, 24]);
        let nabla = v.pointer("/attention_params/512");
        let nf = |k: &str| nabla.and_then(|n| n.get(k)).and_then(Value::as_f64);
        let scale = v
            .pointer("/sr_params/scale_factor/512")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_f64).map(|x| x as f32).collect::<Vec<_>>())
            .or_else(|| v.get("scale_factor").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_f64).map(|x| x as f32).collect()))
            .unwrap_or_else(|| vec![1.0, 2.0, 2.0]);
        if axes.len() != 3 || scale.len() != 3 {
            return Err(KandinskyVsrError::Config("axes_dims/scale_factor: по три оси".into()));
        }
        let c = Self {
            model_dim: u("model_dim", 1792),
            ff_dim: u("ff_dim", 7168),
            num_blocks: u("num_visual_blocks", 32),
            axes_dims: [axes[0], axes[1], axes[2]],
            in_dim: 2 * u("in_visual_dim", 64) + 1,
            out_dim: u("out_visual_dim", 640),
            time_dim: u("time_dim", 512),
            rope_scale: [scale[0], scale[1], scale[2]],
            nabla_threshold: nf("P").or_else(|| v.get("nabla_threshold").and_then(Value::as_f64)).unwrap_or(0.8) as f32,
            nabla_window: [nf("wT").unwrap_or(11.0) as usize, nf("wH").unwrap_or(7.0) as usize, nf("wW").unwrap_or(7.0) as usize],
            tile_sizes: vec![(512, 512), (512, 768), (768, 512)],
        };
        if v.get("visual_cond").and_then(Value::as_bool) == Some(false) {
            return Err(KandinskyVsrError::Config("visual_cond=false: это не SR-модель".into()));
        }
        Ok(c)
    }

    pub fn head_dim(&self) -> usize {
        self.axes_dims.iter().sum()
    }

    pub fn heads(&self) -> usize {
        self.model_dim / self.head_dim()
    }
}

/// `scaling_factor` из `vae/config.json`.
pub fn vae_scaling(bytes: Option<&[u8]>) -> f32 {
    bytes
        .and_then(|b| serde_json::from_slice::<Value>(b).ok())
        .and_then(|v| v.get("scaling_factor").and_then(Value::as_f64))
        .map(|x| x as f32)
        .unwrap_or(0.910_344)
}
