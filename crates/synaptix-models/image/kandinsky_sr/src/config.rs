//! Конфиги Kandinsky ImageSR 2.0: `transformer/config.json`
//! (`KandinskyImageSRBakedTransformer3DModel`), `model_index.json` пайплайна и
//! таблицы «креативности» (уровень 0..8 → шаг потока `t`).

use serde::Deserialize;

use crate::{KandinskySrError, Result};

/// `transformer/config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct DitConfig {
    pub in_visual_dim: usize,
    pub out_visual_dim: usize,
    pub time_dim: usize,
    pub patch_size: [usize; 3],
    pub model_dim: usize,
    pub ff_dim: usize,
    pub num_visual_blocks: usize,
    pub axes_dims: [usize; 3],
    #[serde(default)]
    pub visual_cond: bool,
    pub baked_timesteps: Vec<f32>,
    pub baked_latent_size: usize,
    #[serde(default)]
    pub baked_visual_modulation: bool,
}

impl DitConfig {
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        let c: Self = serde_json::from_slice(bytes).map_err(|e| KandinskySrError::Config(format!("transformer/config.json: {e}")))?;
        if c.visual_cond {
            return Err(KandinskySrError::Config("visual_cond=true не поддержан (у ImageSR 2.0 его нет)".into()));
        }
        if !c.baked_visual_modulation {
            return Err(KandinskySrError::Config("нужна запечённая модуляция (baked_visual_modulation)".into()));
        }
        if c.patch_size[0] != 1 {
            return Err(KandinskySrError::Config(format!("patch_size {:?}: по времени должен быть 1", c.patch_size)));
        }
        Ok(c)
    }

    pub fn head_dim(&self) -> usize {
        self.axes_dims.iter().sum()
    }

    pub fn heads(&self) -> usize {
        self.model_dim / self.head_dim()
    }

    /// Индекс запечённого шага `t` (как `_timestep_indices`: допуск 1e-6).
    pub fn timestep_index(&self, t: f32) -> Result<usize> {
        self.baked_timesteps.iter().position(|&b| (b - t).abs() <= 1e-6).ok_or_else(|| {
            KandinskySrError::Config(format!("t={t} не запечён в модели; есть: {:?}", self.baked_timesteps))
        })
    }
}

/// `model_index.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct PipelineConfig {
    pub upscale_factors: Vec<usize>,
    pub one_step_t_by_factor: std::collections::BTreeMap<String, f32>,
    pub tile_size: usize,
    pub overlap: f32,
}

impl PipelineConfig {
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        serde_json::from_slice(bytes).map_err(|e| KandinskySrError::Config(format!("model_index.json: {e}")))
    }
}

/// Уровни креативности 0..8 по множителям (пресеты пайплайна).
pub const CREATIVITY_X1: [f32; 9] = [0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118];
pub const CREATIVITY_X2: [f32; 9] = [0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30];
pub const CREATIVITY_X4: [f32; 9] = [0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38];
/// Первый ×1-бандл записал умолчание до перекалибровки пресетов.
pub const LEGACY_X1: [f32; 9] = [0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.07, 0.10];
pub const DEFAULT_CREATIVITY: u8 = 4;

/// Шаг `t` по множителю и креативности (как `_resolve_timestep`).
pub fn creativity_timestep(pipe: &PipelineConfig, factor: usize, creativity: u8) -> Result<f32> {
    if creativity > 8 {
        return Err(KandinskySrError::Config(format!("креативность 0..8, пришло {creativity}")));
    }
    let table = match factor {
        1 if pipe.one_step_t_by_factor.get("1") == Some(&LEGACY_X1[4]) => &LEGACY_X1,
        1 => &CREATIVITY_X1,
        2 => &CREATIVITY_X2,
        4 => &CREATIVITY_X4,
        _ => return Err(KandinskySrError::Config(format!("креативность есть только для ×1, ×2, ×4, пришло ×{factor}"))),
    };
    Ok(table[creativity as usize])
}
