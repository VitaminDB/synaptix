//! Конфиг Ideogram 4.6 dev: `transformer/config.json`
//! (`Ideogram46Transformer2DModel`) и константы пайплайна из исходников
//! `ideogram4` (`Ideogram4_6PipelineConfig`, `constants.py`).

use crate::IdeogramError;

/// Слои Qwen3-VL, чьи скрытые состояния склеиваются (индексы выходов слоёв
/// HF-цикла: `captured[layer_idx]` после `decoder_layer`).
pub const ACTIVATION_LAYERS: [usize; 13] = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35];

/// Сторона в пикселях на один токен выхода: VAE ×8, пакет 2×2.
pub const OUT_PX: usize = 16;
/// Сторона в пикселях на один токен референса: VAE ×8, пакет 4×4.
pub const REF_PX: usize = 32;
/// Каналы VAE.
pub const AE_CHANNELS: usize = 32;
/// Пакет латента выхода (2×2) и референса (4×4).
pub const PATCH: usize = 2;
pub const REF_PATCH: usize = 4;

pub const MAX_TEXT_TOKENS: usize = 2048;
pub const MAX_REFERENCE_TOKENS: usize = 20480;
pub const MAX_REFERENCE_PIXELS: usize = 4096 * 4096;
pub const MIN_IMAGE_SIDE: usize = 256;
pub const MAX_IMAGE_SIDE: usize = 8192;
pub const MAX_IMAGE_PIXELS: usize = 4096 * 4096;
pub const MAX_ASPECT: f64 = 6.0;

/// Координаты картинки выхода сдвинуты, чтобы не пересекаться с текстом.
pub const IMAGE_POSITION_OFFSET: u32 = 65536;

/// Пресет сэмплера `V4_6_TURBO_12`: 12 шагов без CFG.
pub const DEFAULT_STEPS: usize = 12;
pub const SCHEDULE_MU: f64 = 1.25;
pub const SCHEDULE_STD: f64 = 2.25;
pub const SCHEDULE_ALPHA: f64 = 0.25;

fn num(v: &serde_json::Value, k: &str, def: usize) -> usize {
    v.get(k).and_then(|x| x.as_u64()).map(|x| x as usize).unwrap_or(def)
}

/// `transformer/config.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct IdeogramConfig {
    pub num_layers: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub adaln_dim: usize,
    /// Каналы упакованного латента выхода (32 × 2²).
    pub in_channels: usize,
    /// Каналы токена референса (32 × 4²).
    pub ref_in_channels: usize,
    /// Ширина текстового условия: 13 слоёв × 4096.
    pub llm_features_dim: usize,
    pub rope_theta: f64,
    pub mrope_section: [usize; 3],
    pub norm_eps: f32,
}

impl IdeogramConfig {
    pub fn from_json(bytes: &[u8]) -> Result<Self, IdeogramError> {
        let v: serde_json::Value =
            serde_json::from_slice(bytes).map_err(|e| IdeogramError::Config(format!("transformer/config.json: {e}")))?;
        let sec: Vec<usize> = v
            .get("mrope_section")
            .and_then(|a| a.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x as usize).collect())
            .unwrap_or_else(|| vec![24, 20, 20]);
        if sec.len() != 3 {
            return Err(IdeogramError::Config(format!("mrope_section {sec:?}: нужно три оси")));
        }
        let c = Self {
            num_layers: num(&v, "num_layers", 34),
            num_heads: num(&v, "num_attention_heads", 18),
            head_dim: num(&v, "attention_head_dim", 256),
            intermediate: num(&v, "intermediate_size", 12288),
            adaln_dim: num(&v, "adaln_dim", 512),
            in_channels: num(&v, "in_channels", 128),
            ref_in_channels: num(&v, "ref_in_channels", 512),
            llm_features_dim: num(&v, "llm_features_dim", 4096 * ACTIVATION_LAYERS.len()),
            rope_theta: v.get("rope_theta").and_then(|x| x.as_f64()).unwrap_or(5e6),
            mrope_section: [sec[0], sec[1], sec[2]],
            norm_eps: v.get("norm_eps").and_then(|x| x.as_f64()).unwrap_or(1e-5) as f32,
        };
        if c.in_channels != AE_CHANNELS * PATCH * PATCH || c.ref_in_channels != AE_CHANNELS * REF_PATCH * REF_PATCH {
            return Err(IdeogramError::Config(format!(
                "каналы {} / {} не сходятся с VAE на {AE_CHANNELS} каналов и пакетами 2×2 / 4×4",
                c.in_channels, c.ref_in_channels
            )));
        }
        if c.llm_features_dim % ACTIVATION_LAYERS.len() != 0 {
            return Err(IdeogramError::Config(format!(
                "llm_features_dim {} не делится на {} слоёв",
                c.llm_features_dim,
                ACTIVATION_LAYERS.len()
            )));
        }
        Ok(c)
    }

    pub fn hidden(&self) -> usize {
        self.num_heads * self.head_dim
    }

    /// Параметров в блоке (для оценки памяти).
    pub fn block_params(&self) -> usize {
        let d = self.hidden();
        4 * d * d + 3 * d * self.intermediate + self.adaln_dim * 4 * d
    }

    /// Ширина скрытого состояния энкодера (4096 у Qwen3-VL-8B).
    pub fn text_hidden(&self) -> usize {
        self.llm_features_dim / ACTIVATION_LAYERS.len()
    }
}

/// Проверка размера картинки (выход и каждый референс), как
/// `_check_image_size`.
pub fn check_image_size(name: &str, w: usize, h: usize) -> Result<(), IdeogramError> {
    let (lo, hi) = (w.min(h), w.max(h));
    if lo < MIN_IMAGE_SIDE || hi > MAX_IMAGE_SIDE || w * h > MAX_IMAGE_PIXELS || hi as f64 > MAX_ASPECT * lo as f64 {
        return Err(IdeogramError::Config(format!(
            "{name}: {w}×{h} вне поддерживаемых размеров — стороны {MIN_IMAGE_SIDE}…{MAX_IMAGE_SIDE}, \
             не больше {MAX_IMAGE_PIXELS} пикселей и соотношение сторон до 6:1"
        )));
    }
    Ok(())
}

/// Размер, к которому приводится референс: площадь ≤ 4096², стороны вниз до
/// кратного 32 (`_snap_reference_size`).
pub fn snap_reference_size(w: usize, h: usize) -> (usize, usize) {
    let scale = (MAX_REFERENCE_PIXELS as f64 / (w * h).max(1) as f64).sqrt().min(1.0);
    let snap = |v: usize| ((v as f64 * scale) as usize / REF_PX * REF_PX).max(REF_PX);
    (snap(w), snap(h))
}

/// Сторона выхода — вниз до кратного 16 (не меньше 16).
pub fn snap_side(v: usize) -> usize {
    (v / OUT_PX).max(1) * OUT_PX
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_dev_config() {
        let j = br#"{"adaln_dim":512,"attention_head_dim":256,"in_channels":128,"intermediate_size":12288,
            "llm_features_dim":53248,"mrope_section":[24,20,20],"norm_eps":1e-05,"num_attention_heads":18,
            "num_layers":34,"ref_in_channels":512,"rope_theta":5000000}"#;
        let c = IdeogramConfig::from_json(j).unwrap();
        assert_eq!((c.hidden(), c.text_hidden(), c.mrope_section), (4608, 4096, [24, 20, 20]));
        // 34 блока ≈ 8,9 млрд параметров — основная часть 9,3B.
        assert_eq!(c.block_params() * c.num_layers, 34 * (4 * 4608 * 4608 + 3 * 4608 * 12288 + 512 * 4 * 4608));
    }

    #[test]
    fn sizes() {
        assert_eq!(snap_reference_size(1000, 700), (992, 672));
        let (w, h) = snap_reference_size(8000, 6000);
        assert!(w * h <= MAX_REFERENCE_PIXELS && w % 32 == 0 && h % 32 == 0);
        assert!(check_image_size("x", 1024, 1024).is_ok());
        assert!(check_image_size("x", 256, 2000).is_err());
        assert!(check_image_size("x", 200, 512).is_err());
    }
}
