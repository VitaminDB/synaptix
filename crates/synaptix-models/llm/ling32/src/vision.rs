//! Vision/Video башня Ling-3.2-Air (`model.visual.*` через общий [`synaptix_vlm_qwen3::VisionTower`]
//! с `disable_merger_proj = true` и CLIP-нормализацией + проектор `linear_proj.{0,2}`),
//! разметка видео с таймкодами и 3D M-RoPE (`get_rope_index`).

use std::path::Path;

use synaptix_bundle::Bundle;
use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::grad::no_grad;
use synaptix_core::tensor::Tensor;
use synaptix_llm_common::ModelError;
use synaptix_vlm_qwen3::{
    BundleVisionWeights, PreprocessLimits, VideoLimits, VisionConfig, VisionTower, VisionWeights,
    CLIP_IMAGE_MEAN, CLIP_IMAGE_STD,
};

use crate::config::Ling32Config;

pub const VISION_START_TOKEN: &str = "<|vision_start|>";
pub const VISION_END_TOKEN: &str = "<|vision_end|>";
pub const VIDEO_START_TOKEN: &str = "<|video_start|>";
pub const VIDEO_END_TOKEN: &str = "<|video_end|>";
pub const IMAGE_PAD_TOKEN: &str = "<|image_pad|>";
pub const VIDEO_PAD_TOKEN: &str = "<|video_pad|>";

fn fe(e: impl std::fmt::Display) -> ModelError {
    ModelError::Forward(e.to_string())
}

/// Двухслойный проектор `linear_proj`: `Linear(4608 -> 2560) -> GELU(exact) -> Linear(2560 -> 2560)`.
pub struct Ling32Vision {
    pub tower: VisionTower,
    proj0_wt: Tensor,
    proj0_b: Tensor,
    proj2_wt: Tensor,
    proj2_b: Tensor,
}

/// Разметка видео-блока в промпте Ling-3.2-Air (`use_interleaved_frame_timestamp = true`).
#[derive(Debug, Clone)]
pub struct Ling32VideoInfo {
    pub groups: usize,
    pub tokens_per_group: usize,
    pub timestamps: Vec<f32>,
    pub grid_hw: (usize, usize),
}

impl Ling32VideoInfo {
    /// Точный формат `processing_bailingmm2.py`:
    /// `<|video_start|><{t:.1} seconds><|vision_start|><|video_pad|>...<|vision_end|>...<|video_end|>`
    pub fn prompt_block(&self) -> String {
        let mut s = String::new();
        s.push_str(VIDEO_START_TOKEN);
        let pads = VIDEO_PAD_TOKEN.repeat(self.tokens_per_group);
        for g in 0..self.groups {
            let ts = self.timestamps.get(g).copied().unwrap_or(0.0);
            s.push_str(&format!("<{ts:.1} seconds>{VISION_START_TOKEN}{pads}{VISION_END_TOKEN}"));
        }
        s.push_str(VIDEO_END_TOKEN);
        s
    }
}

/// Медиа-вход одной модальности (картинки или видео) в порядке появления в промпте.
pub struct Ling32MediaInput {
    pub pad: u32,
    /// `[N_total, hidden]` BF16 — все токены этой модальности подряд.
    pub embeds: Tensor,
    /// Сетка `(grid_h, grid_w)` (после `spatial_merge_size`) каждого блока
    /// (картинки или группы кадров видео, для каждого `t = 1`).
    pub grids: Vec<(usize, usize)>,
}

impl Ling32Vision {
    pub fn load_from_bundle(
        path: impl AsRef<Path>,
        device: Device,
        dtype: DType,
    ) -> Result<Self, ModelError> {
        let path = path.as_ref();
        let bundle = Bundle::open(path).map_err(|e| ModelError::Load(e.to_string()))?;
        let cfg_bytes = bundle
            .read_file("config.json")
            .map_err(|e| ModelError::Load(format!("config.json: {e}")))?
            .into_owned();
        let pp_bytes = bundle.read_file("preprocessor_config.json").ok().map(|b| b.into_owned());
        drop(bundle);

        let mut vcfg =
            VisionConfig::from_hf_bytes(&cfg_bytes).map_err(|e| ModelError::Load(e.to_string()))?;
        // Ling-3.2-Air использует CLIP-нормализацию (берём из preprocessor_config.json или константы CLIP).
        let (mean, std) = parse_norm(pp_bytes.as_deref()).unwrap_or((CLIP_IMAGE_MEAN, CLIP_IMAGE_STD));
        vcfg.image_mean = mean;
        vcfg.image_std = std;

        let weights = BundleVisionWeights::open(path).map_err(|e| ModelError::Load(e.to_string()))?;
        let tower = VisionTower::build(vcfg, &weights, device, dtype)
            .map_err(|e| ModelError::Load(e.to_string()))?;

        let load_lin = |key: &str| -> Result<(Tensor, Tensor), ModelError> {
            let w = weights
                .tensor(&format!("{key}.weight"), device, dtype)
                .map_err(|e| ModelError::Load(e.to_string()))?;
            let wt = w.transpose(0, 1).and_then(|t| t.contiguous()).map_err(fe)?;
            let b = weights
                .tensor(&format!("{key}.bias"), device, dtype)
                .map_err(|e| ModelError::Load(e.to_string()))?;
            Ok((wt, b))
        };
        let (proj0_wt, proj0_b) = load_lin("linear_proj.0")?;
        let (proj2_wt, proj2_b) = load_lin("linear_proj.2")?;

        Ok(Self { tower, proj0_wt, proj0_b, proj2_wt, proj2_b })
    }

    fn project(&self, merged: &Tensor) -> Result<Tensor, ModelError> {
        let h = merged.matmul(&self.proj0_wt).map_err(fe)?;
        let h = h.broadcast_add(&self.proj0_b).map_err(fe)?;
        let h = h.gelu_exact().map_err(fe)?;
        let h = h.matmul(&self.proj2_wt).map_err(fe)?;
        let h = h.broadcast_add(&self.proj2_b).map_err(fe)?;
        if h.dtype() == DType::BF16 {
            Ok(h)
        } else {
            h.to_dtype(DType::BF16).map_err(fe)
        }
    }

    pub fn image_limits(&self, max_tokens: Option<usize>) -> PreprocessLimits {
        let mut limits = PreprocessLimits::default();
        if let Some(cap) = max_tokens {
            let unit = self.tower.config.size_factor();
            limits.max_pixels = cap.max(1) * unit * unit;
            limits.min_pixels = limits.min_pixels.min(limits.max_pixels);
        }
        limits
    }

    /// Картинка → `[N, 2560]` BF16 и merged-сетка `(h, w)`.
    pub fn encode_image(
        &self,
        path: impl AsRef<Path>,
        limits: PreprocessLimits,
    ) -> Result<(Tensor, (usize, usize)), ModelError> {
        let prepared =
            synaptix_vlm_qwen3::prepare_image(path, &self.tower.config, limits, self.tower.device)
                .map_err(|e| ModelError::Load(format!("image: {e}")))?;
        let merge = self.tower.config.spatial_merge_size.max(1);
        let grid = (prepared.grid.h / merge, prepared.grid.w / merge);
        let merged = no_grad(|| self.tower.forward(&prepared.patches, prepared.grid))
            .map_err(|e| ModelError::Forward(format!("vision forward: {e}")))?;
        let feats = no_grad(|| self.project(&merged))?;
        Ok((feats, grid))
    }

    /// Видео → `[N, 2560]` BF16 и метаданные для промпта с таймкодами.
    pub fn encode_video_limited(
        &self,
        path: impl AsRef<Path>,
        limits: VideoLimits,
    ) -> Result<(Tensor, Ling32VideoInfo), ModelError> {
        let prepared =
            synaptix_vlm_qwen3::prepare_video(path, &self.tower.config, limits, self.tower.device)
                .map_err(|e| ModelError::Load(format!("video: {e}")))?;
        let merged = no_grad(|| self.tower.forward(&prepared.patches, prepared.grid))
            .map_err(|e| ModelError::Forward(format!("vision forward: {e}")))?;
        let feats = no_grad(|| self.project(&merged))?;
        let merge = self.tower.config.spatial_merge_size.max(1);
        let info = Ling32VideoInfo {
            groups: prepared.grid.t,
            tokens_per_group: (prepared.grid.h * prepared.grid.w) / self.tower.config.merge_unit(),
            timestamps: prepared.group_timestamps,
            grid_hw: (prepared.grid.h / merge, prepared.grid.w / merge),
        };
        Ok((feats, info))
    }
}

fn parse_norm(bytes: Option<&[u8]>) -> Option<([f32; 3], [f32; 3])> {
    let v: serde_json::Value = serde_json::from_slice(bytes?).ok()?;
    let arr3 = |k: &str| -> Option<[f32; 3]> {
        let a = v.get(k)?.as_array()?;
        if a.len() < 3 {
            return None;
        }
        Some([a[0].as_f64()? as f32, a[1].as_f64()? as f32, a[2].as_f64()? as f32])
    };
    Some((arr3("image_mean")?, arr3("image_std")?))
}

/// Вычисляет 3D M-RoPE позиции `[3 * T]` (`T`-строка, `H`-строка, `W`-строка) и `mrope_delta`
/// точно по `BailingMoeV3VLModel::get_rope_index` (`modeling_bailing_moe_v3_vl.py`).
///
/// Для каждого визуального блока `(grid_h, grid_w)` (`llm_grid_t = 1`):
/// - `t_pos = st_idx + text_len`
/// - `h_pos = h - (grid_h - 1) / 2 + t_pos`
/// - `w_pos = w - (grid_w - 1) / 2 + t_pos`
/// Следующий текстовый сегмент начинается с `t_pos + 1`.
pub fn compute_mrope_positions(
    ids: &[u32],
    media: &[Ling32MediaInput],
    cfg: &Ling32Config,
) -> Result<(Vec<i32>, i32), ModelError> {
    let n = ids.len();
    let mut pos_t = Vec::with_capacity(n);
    let mut pos_h = Vec::with_capacity(n);
    let mut pos_w = Vec::with_capacity(n);

    let img_pad = cfg.image_token_id;
    let vid_pad = cfg.video_token_id;

    let mut grid_cursors: Vec<usize> = vec![0; media.len()];
    let mut st = 0usize;
    let mut cur_t: i32 = 0;

    while st < n {
        // Ищем следующий токен-заполнитель среди присутствующих в `media`.
        let mut next_pos = None;
        let mut next_mi = 0usize;
        for (i, &tok) in ids[st..].iter().enumerate() {
            if let Some(mi) = media.iter().position(|m| m.pad == tok) {
                if grid_cursors[mi] < media[mi].grids.len()
                    && (img_pad == Some(tok) || vid_pad == Some(tok))
                {
                    next_pos = Some(st + i);
                    next_mi = mi;
                    break;
                }
            }
        }

        let Some(ed) = next_pos else {
            // Хвостовой текст
            let text_len = n - st;
            for k in 0..text_len {
                let p = cur_t + k as i32;
                pos_t.push(p);
                pos_h.push(p);
                pos_w.push(p);
            }
            break;
        };

        // Текст до визуального блока
        let text_len = ed - st;
        for k in 0..text_len {
            let p = cur_t + k as i32;
            pos_t.push(p);
            pos_h.push(p);
            pos_w.push(p);
        }
        cur_t += text_len as i32;

        // Визуальный блок (t = 1, h = gh, w = gw)
        let (gh, gw) = media[next_mi].grids[grid_cursors[next_mi]];
        grid_cursors[next_mi] += 1;
        let block_len = gh * gw;
        if ed + block_len > n {
            return Err(ModelError::Forward(format!(
                "M-RoPE: визуальный блок {gh}x{gw}={block_len} выходит за длину промпта {n} на позиции {ed}"
            )));
        }
        let t_val = cur_t;
        let h_off = (gh.saturating_sub(1) / 2) as i32;
        let w_off = (gw.saturating_sub(1) / 2) as i32;
        for h in 0..gh {
            for w in 0..gw {
                pos_t.push(t_val);
                pos_h.push(h as i32 - h_off + t_val);
                pos_w.push(w as i32 - w_off + t_val);
            }
        }
        // `st_idx = llm_pos_ids_list[-1][0].max() + 1` → для t=1 это `t_val + 1`.
        cur_t = t_val + 1;
        st = ed + block_len;
    }

    let max_t = pos_t.iter().copied().max().unwrap_or(-1);
    let delta = (max_t + 1) - n as i32;

    let mut pos3 = Vec::with_capacity(3 * n);
    pos3.extend_from_slice(&pos_t);
    pos3.extend_from_slice(&pos_h);
    pos3.extend_from_slice(&pos_w);
    Ok((pos3, delta))
}

/// Вырезает срез `pos3` `[3, chunk_len]` из полного `pos3` `[3, total_len]` для чанка `[off..end]`.
pub fn slice_pos3(pos3: &[i32], total_len: usize, off: usize, end: usize) -> Vec<i32> {
    let clen = end - off;
    let mut out = Vec::with_capacity(3 * clen);
    for axis in 0..3 {
        let base = axis * total_len;
        out.extend_from_slice(&pos3[base + off..base + end]);
    }
    out
}

/// Собирает визуальные эмбеддинги и их локальные индексы для чанка `ids[off..end]`.
/// `cursors[mi]` — сколько строк `media[mi].embeds` уже потреблено до `off`.
pub fn collect_chunk_splice(
    ids_chunk: &[u32],
    media: &[Ling32MediaInput],
    cursors: &mut [usize],
    device: Device,
) -> Result<Option<(Tensor, Tensor)>, ModelError> {
    let mut runs: Vec<(usize, usize, usize)> = Vec::new(); // (mi, src_start, len)
    let mut dst_idx: Vec<u32> = Vec::new();

    let mut i = 0usize;
    while i < ids_chunk.len() {
        let tok = ids_chunk[i];
        if let Some(mi) = media.iter().position(|m| m.pad == tok) {
            let start = i;
            while i < ids_chunk.len() && ids_chunk[i] == tok {
                dst_idx.push(i as u32);
                i += 1;
            }
            let len = i - start;
            let src_start = cursors[mi];
            let total_rows = media[mi].embeds.dims()[0];
            if src_start + len > total_rows {
                return Err(ModelError::Forward(format!(
                    "медиа-токен {tok}: запрошено {} строк, доступно {}",
                    src_start + len,
                    total_rows
                )));
            }
            runs.push((mi, src_start, len));
            cursors[mi] += len;
        } else {
            i += 1;
        }
    }

    if dst_idx.is_empty() {
        return Ok(None);
    }

    let mut slices: Vec<Tensor> = Vec::with_capacity(runs.len());
    for (mi, src_start, len) in runs {
        let s = media[mi]
            .embeds
            .narrow(0, src_start, len)
            .and_then(|t| t.contiguous())
            .map_err(fe)?;
        let s = if s.device() == device {
            s
        } else {
            s.to_device(device).map_err(fe)?
        };
        let s = if s.dtype() == DType::BF16 {
            s
        } else {
            s.to_dtype(DType::BF16).map_err(fe)?
        };
        slices.push(s);
    }
    let vis = if slices.len() == 1 {
        slices.pop().unwrap()
    } else {
        let refs: Vec<&Tensor> = slices.iter().collect();
        Tensor::cat(&refs, 0).map_err(fe)?
    };
    let idx_t = Tensor::from_slice(&dst_idx, &[dst_idx.len()], device).map_err(fe)?;
    Ok(Some((vis, idx_t)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mrope_single_image_matches_hf() {
        let cfg_json = r#"{
            "image_token_id": 157157,
            "video_token_id": 156909,
            "text_config": {
                "num_hidden_layers": 2, "hidden_size": 64, "intermediate_size": 128,
                "vocab_size": 200000, "max_position_embeddings": 1024, "num_attention_heads": 4
            }
        }"#;
        let cfg = Ling32Config::from_bytes(cfg_json.as_bytes()).unwrap();
        // 3 text tokens, then 2x3 image (6 tokens), then 2 text tokens -> total 11
        let ids = vec![10, 11, 12, 157157, 157157, 157157, 157157, 157157, 157157, 20, 21];
        let dummy = Tensor::zeros(vec![6, 64], DType::BF16, Device::Cpu).unwrap();
        let media = vec![Ling32MediaInput {
            pad: 157157,
            embeds: dummy,
            grids: vec![(2, 3)],
        }];
        let (pos3, delta) = compute_mrope_positions(&ids, &media, &cfg).unwrap();
        let n = ids.len();
        let pt = &pos3[0..n];
        let ph = &pos3[n..2 * n];
        let pw = &pos3[2 * n..3 * n];
        // Text: 0,1,2; Image t=3 (all 6); Tail text: 4,5
        assert_eq!(pt, &[0, 1, 2, 3, 3, 3, 3, 3, 3, 4, 5]);
        // h_off = (2-1)/2 = 0 -> h in {0,1} + 3 = {3,4}
        assert_eq!(ph, &[0, 1, 2, 3, 3, 3, 4, 4, 4, 4, 5]);
        // w_off = (3-1)/2 = 1 -> w in {0,1,2} - 1 + 3 = {2,3,4}
        assert_eq!(pw, &[0, 1, 2, 2, 3, 4, 2, 3, 4, 4, 5]);
        // max_t + 1 - 11 = 6 - 11 = -5
        assert_eq!(delta, -5);
    }
}
