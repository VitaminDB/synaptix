//! Зрение Mistral 5: башня Pixtral, слияние патчей 2×2 и адаптер в пространство
//! языковой модели (vLLM `PixtralForConditionalGeneration`, mistral_common
//! `ImageEncoder`).
//!
//! * Картинка уменьшается так, чтобы большая сторона была не больше
//!   `max_image_size`, и растягивается до сетки токенов: сторона в токенах —
//!   `⌈px / (patch · merge)⌉`, в пикселях — `токены · patch · merge`
//!   (бикубика OpenCV), затем нормировка CLIP.
//! * Патч 14×14 → линейный слой (свёртка без смещения), RMS-норма `ln_pre`.
//! * 30 слоёв: RMS-норма, внимание по всем патчам картинки (без маски) с
//!   двумерным RoPE, RMS-норма, SwiGLU. Двумерный RoPE Pixtral вращает
//!   соседние пары измерений: первые 32 пары — номером строки патча, следующие
//!   32 — номером столбца. Строки Q и K в весах переставлены (чётные
//!   измерения, затем нечётные), чтобы вращать раздельной раскладкой одним
//!   слитным ядром; скалярные произведения Q·K от перестановки не меняются.
//! * RMS-норма перед проектором, слияние блоков 2×2 (признак `d·4 + i·2 + j`,
//!   как `F.unfold`), `merging_layer`, адаптер `w_out(gelu(w_in(x)))`.
//!
//! В промпте картинка — `([IMG]·cols + [IMG_BREAK])·rows`, последний
//! `[IMG_BREAK]` заменён на `[IMG_END]`; признаки подставляются только на
//! место `[IMG]`, по строкам сетки.

use std::path::Path;

use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;
use synaptix_llm_common::{ModelError, WeightSource};
use synaptix_nn::linear::Linear;
use synaptix_nn::module::Module;
use synaptix_ops::norm::rms_norm::rms_norm;
use synaptix_ops::pos::rope::{apply_rope_with_cossin, RopeLayout};

use crate::config::VisionConfig;
use crate::loader::Mistral5Weights;

type R<T> = Result<T, ModelError>;

fn fe(e: impl std::fmt::Display) -> ModelError {
    ModelError::Forward(e.to_string())
}

/// Среднее и разброс каналов (CLIP), как `DATASET_MEAN`/`DATASET_STD` mistral_common.
const MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
const STD: [f32; 3] = [0.268_629_54, 0.261_302_58, 0.275_777_1];
/// eps RMS-норм башни и проектора.
const EPS: f32 = 1e-5;
/// Счёт башни. BF16, как у vLLM; в F32 башня совпадает с F32-эталоном до 4·10⁻⁵,
/// а BF16 (и наш, и эталонный) отходит от F32 на 13–17 % — башня так чувствительна.
const DT: DType = DType::BF16;

/// Картинка, готовая к башне: нормированные пиксели `[3, h, w]` и сетка
/// токенов `rows × cols` (после слияния патчей).
#[derive(Debug, Clone)]
pub struct Prepared {
    pub pixels: Vec<f32>,
    pub h: usize,
    pub w: usize,
    pub rows: usize,
    pub cols: usize,
}

/// Сетка токенов `(cols, rows)` картинки `w × h` по правилу mistral_common:
/// сначала уменьшение до `max_side` по большей стороне, затем `⌈px / unit⌉`.
pub fn token_grid(w: usize, h: usize, max_side: usize, unit: usize) -> (usize, usize) {
    let (mut wf, mut hf) = (w as f64, h as f64);
    let ratio = (hf / max_side as f64).max(wf / max_side as f64);
    if ratio > 1.0 {
        wf = (wf / ratio).round().max(1.0);
        hf = (hf / ratio).round().max(1.0);
    }
    let (wi, hi) = (wf as usize, hf as usize);
    ((wi - 1) / unit + 1, (hi - 1) / unit + 1)
}

/// Загрузить и подготовить картинку. `max_tokens` — потолок длины блока в
/// промпте (`rows · (cols + 1)`): если больше, картинка уменьшается.
pub fn prepare(path: &Path, cfg: &VisionConfig, max_tokens: Option<usize>) -> R<Prepared> {
    let img = synaptix_io::image::png::load_image_rgba(path, Device::Cpu).map_err(|e| ModelError::Load(format!("картинка: {e}")))?;
    let d = img.dims().to_vec();
    let src = img.flatten_all().and_then(|t| t.to_vec1::<f32>()).map_err(fe)?;
    let (h, w) = (d[1], d[2]);
    // Прозрачное — на белом фоне, значения 0…255 (как PIL → numpy в mistral_common).
    let n = h * w;
    let mut rgb = vec![0f32; 3 * n];
    for i in 0..n {
        let a = src[3 * n + i];
        for c in 0..3 {
            rgb[c * n + i] = (src[c * n + i] * a + (1.0 - a)) * 255.0;
        }
    }
    prepare_rgb255(&rgb, h, w, cfg, max_tokens)
}

/// [`prepare`] по готовому планарному RGB `[3, h, w]` в `0…255`.
pub fn prepare_rgb255(rgb: &[f32], h: usize, w: usize, cfg: &VisionConfig, max_tokens: Option<usize>) -> R<Prepared> {
    let unit = cfg.patch * cfg.merge;
    let mut side = cfg.image_size;
    let (mut cols, mut rows) = token_grid(w, h, side, unit);
    if let Some(cap) = max_tokens.filter(|c| *c > 0) {
        while rows * (cols + 1) > cap && side > unit {
            side = side * 9 / 10;
            (cols, rows) = token_grid(w, h, side, unit);
        }
    }
    let (nh, nw) = (rows * unit, cols * unit);
    let mut px = synaptix_vision::transforms::resize::resize_bicubic_cv2_chw(rgb, 3, h, w, nh, nw);
    let plane = nh * nw;
    for c in 0..3 {
        for v in &mut px[c * plane..(c + 1) * plane] {
            *v = (*v / 255.0 - MEAN[c]) / STD[c];
        }
    }
    Ok(Prepared { pixels: px, h: nh, w: nw, rows, cols })
}

/// Строки промпта картинки (`[IMG]`/`[IMG_BREAK]`/`[IMG_END]`) по сетке.
pub fn image_tokens(cfg: &VisionConfig, rows: usize, cols: usize) -> Vec<u32> {
    let mut t = Vec::with_capacity(rows * (cols + 1));
    for _ in 0..rows {
        t.extend(std::iter::repeat_n(cfg.image_token_id, cols));
        t.push(cfg.image_break_token_id);
    }
    if let Some(last) = t.last_mut() {
        *last = cfg.image_end_token_id;
    }
    t
}

struct Layer {
    attn_norm: Tensor,
    qkv: Linear,
    wo: Linear,
    ffn_norm: Tensor,
    w1: Linear,
    w3: Linear,
    w2: Linear,
}

pub struct Mistral5Vision {
    cfg: VisionConfig,
    patch: Linear,
    ln_pre: Tensor,
    layers: Vec<Layer>,
    pre_norm: Option<Tensor>,
    merge: Option<Linear>,
    w_in: Linear,
    w_out: Linear,
    device: Device,
}

impl Mistral5Vision {
    /// Есть ли башня в бандле.
    pub fn present(w: &Mistral5Weights) -> bool {
        w.config.vision.is_some() && w.contains("vision_encoder.patch_conv.weight")
    }

    pub fn load(w: &Mistral5Weights, device: Device) -> R<Self> {
        let cfg = w.config.vision.clone().ok_or_else(|| ModelError::Load("в params.json нет vision_encoder".into()))?;
        let t = |k: &str| w.tensor(k, device, DT);
        let lin = |t: Tensor| Linear::new(t, None).map_err(|e| ModelError::Load(e.to_string()));
        let hd = cfg.hidden / cfg.heads;
        // Перестановка измерений головы: чётные, затем нечётные (для Q и K).
        let mut perm = Vec::with_capacity(2 * cfg.hidden);
        for part in 0..2 {
            for head in 0..cfg.heads {
                for j in 0..hd {
                    let src = if j < hd / 2 { 2 * j } else { 2 * (j - hd / 2) + 1 };
                    perm.push((part * cfg.hidden + head * hd + src) as u32);
                }
            }
        }
        let perm = Tensor::from_vec(perm, vec![2 * cfg.hidden], device).map_err(fe)?;
        let mut layers = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let p = format!("vision_encoder.transformer.layers.{l}");
            let qk = Tensor::cat(&[&t(&format!("{p}.attention.wq.weight"))?, &t(&format!("{p}.attention.wk.weight"))?], 0).map_err(fe)?;
            let qk = qk.index_select(0, &perm).map_err(fe)?;
            let qkv = Tensor::cat(&[&qk, &t(&format!("{p}.attention.wv.weight"))?], 0).map_err(fe)?;
            layers.push(Layer {
                attn_norm: t(&format!("{p}.attention_norm.weight"))?,
                qkv: lin(qkv)?,
                wo: lin(t(&format!("{p}.attention.wo.weight"))?)?,
                ffn_norm: t(&format!("{p}.ffn_norm.weight"))?,
                w1: lin(t(&format!("{p}.feed_forward.w1.weight"))?)?,
                w3: lin(t(&format!("{p}.feed_forward.w3.weight"))?)?,
                w2: lin(t(&format!("{p}.feed_forward.w2.weight"))?)?,
            });
        }
        let conv = t("vision_encoder.patch_conv.weight")?;
        let k = conv.dims()[1..].iter().product::<usize>();
        let patch = lin(conv.reshape(vec![cfg.hidden, k]).map_err(fe)?)?;
        let pre_norm = if w.contains("pre_mm_projector_norm.weight") { Some(t("pre_mm_projector_norm.weight")?) } else { None };
        let merge = if w.contains("patch_merger.merging_layer.weight") { Some(lin(t("patch_merger.merging_layer.weight")?)?) } else { None };
        Ok(Self {
            patch,
            ln_pre: t("vision_encoder.ln_pre.weight")?,
            layers,
            pre_norm,
            merge,
            w_in: lin(t("vision_language_adapter.w_in.weight")?)?,
            w_out: lin(t("vision_language_adapter.w_out.weight")?)?,
            cfg,
            device,
        })
    }

    pub fn config(&self) -> &VisionConfig {
        &self.cfg
    }

    /// Признаки картинки `[rows · cols, H_lm]` BF16 — по строкам сетки токенов.
    pub fn encode(&self, p: &Prepared) -> R<Tensor> {
        let c = &self.cfg;
        let ps = c.patch;
        let (gh, gw) = (p.h / ps, p.w / ps);
        let n = gh * gw;
        // Патчи по строкам, внутри патча — (канал, строка, столбец), как свёртка.
        let k = 3 * ps * ps;
        let plane = p.h * p.w;
        let mut patches = vec![0f32; n * k];
        for py in 0..gh {
            for px in 0..gw {
                let dst = &mut patches[(py * gw + px) * k..(py * gw + px + 1) * k];
                for ch in 0..3 {
                    for y in 0..ps {
                        let row = ch * plane + (py * ps + y) * p.w + px * ps;
                        dst[(ch * ps + y) * ps..(ch * ps + y + 1) * ps].copy_from_slice(&p.pixels[row..row + ps]);
                    }
                }
            }
        }
        let x = Tensor::from_vec(patches, vec![n, k], self.device).and_then(|t| t.to_dtype(DT)).map_err(fe)?;
        let mut h = rms_norm(&self.patch.forward(&x).map_err(fe)?, &self.ln_pre, EPS).map_err(fe)?;
        let (cos, sin) = self.rope_tables(gh, gw)?;
        for l in &self.layers {
            h = self.layer(l, &h, n, &cos, &sin)?;
        }
        if let Some(norm) = &self.pre_norm {
            h = rms_norm(&h, norm, EPS).map_err(fe)?;
        }
        if let Some(merge) = &self.merge {
            let m = c.merge;
            let d = c.hidden;
            // [gh, gw, D] → [gh/m, m, gw/m, m, D] → [gh/m, gw/m, D, m, m] → [N/m², D·m²].
            let g = h
                .reshape(vec![gh / m, m, gw / m, m, d])
                .and_then(|t| t.permute(vec![0, 2, 4, 1, 3]))
                .and_then(|t| t.contiguous())
                .and_then(|t| t.reshape(vec![n / (m * m), d * m * m]))
                .map_err(fe)?;
            h = merge.forward(&g).map_err(fe)?;
        }
        let a = self.w_in.forward(&h).map_err(fe)?;
        let a = if c.gelu_tanh { a.gelu_tanh() } else { a.gelu_exact() }.map_err(fe)?;
        self.w_out.forward(&a).map_err(fe)
    }

    /// cos/sin `[N, hd/2]` раздельной раскладки: пара `j < hd/4` вращается
    /// строкой патча с частотой `θ^(−4j/hd)`, пара `j ≥ hd/4` — столбцом с
    /// частотой `θ^(−(4(j − hd/4) + 2)/hd)` (`freqs[::2]` и `freqs[1::2]` vLLM).
    fn rope_tables(&self, gh: usize, gw: usize) -> R<(Tensor, Tensor)> {
        let hd = self.cfg.hidden / self.cfg.heads;
        let half = hd / 2;
        let q = half / 2;
        let theta = self.cfg.rope_theta as f64;
        let freq: Vec<f64> = (0..half)
            .map(|j| {
                let e = if j < q { 4 * j } else { 4 * (j - q) + 2 };
                theta.powf(-(e as f64) / hd as f64)
            })
            .collect();
        let n = gh * gw;
        let mut cos = vec![0f32; n * half];
        let mut sin = vec![0f32; n * half];
        for r in 0..gh {
            for c in 0..gw {
                let i = r * gw + c;
                for (j, f) in freq.iter().enumerate() {
                    let a = (if j < q { r } else { c }) as f64 * f;
                    cos[i * half + j] = a.cos() as f32;
                    sin[i * half + j] = a.sin() as f32;
                }
            }
        }
        Ok((
            Tensor::from_vec(cos, vec![n, half], self.device).map_err(fe)?,
            Tensor::from_vec(sin, vec![n, half], self.device).map_err(fe)?,
        ))
    }

    fn layer(&self, l: &Layer, h: &Tensor, n: usize, cos: &Tensor, sin: &Tensor) -> R<Tensor> {
        let c = &self.cfg;
        let (heads, d) = (c.heads, c.hidden);
        let hd = d / heads;
        let x = rms_norm(h, &l.attn_norm, EPS).map_err(fe)?;
        let qkv = l.qkv.forward(&x).map_err(fe)?;
        let head = |off: usize| -> R<Tensor> {
            qkv.narrow(1, off, d)
                .and_then(|t| t.contiguous())
                .and_then(|t| t.reshape(vec![1usize, n, heads, hd]))
                .and_then(|t| t.permute(vec![0, 2, 1, 3]))
                .and_then(|t| t.contiguous())
                .map_err(fe)
        };
        let q = apply_rope_with_cossin(&head(0)?, cos, sin, RopeLayout::Split).map_err(fe)?;
        let k = apply_rope_with_cossin(&head(d)?, cos, sin, RopeLayout::Split).map_err(fe)?;
        let v = head(2 * d)?;
        let o = q.flash_attention(&k, &v, 1.0 / (hd as f32).sqrt(), false).map_err(fe)?;
        let o = o
            .permute(vec![0, 2, 1, 3])
            .and_then(|t| t.contiguous())
            .and_then(|t| t.reshape(vec![n, d]))
            .map_err(fe)?;
        let h = h.add(&l.wo.forward(&o).map_err(fe)?).map_err(fe)?;
        let x = rms_norm(&h, &l.ffn_norm, EPS).map_err(fe)?;
        let a = l.w1.forward(&x).and_then(|g| g.silu_and_mul(&l.w3.forward(&x)?)).map_err(fe)?;
        h.add(&l.w2.forward(&a).map_err(fe)?).map_err(fe)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> VisionConfig {
        VisionConfig {
            hidden: 2048,
            layers: 30,
            heads: 16,
            intermediate: 6144,
            patch: 14,
            image_size: 1540,
            merge: 2,
            rope_theta: 10000.0,
            image_token_id: 10,
            image_break_token_id: 12,
            image_end_token_id: 13,
            gelu_tanh: true,
        }
    }

    #[test]
    fn grid_matches_mistral_common() {
        // 1540 — потолок большей стороны, сторона токена 28 px.
        assert_eq!(token_grid(800, 600, 1540, 28), (29, 22));
        assert_eq!(token_grid(3080, 1000, 1540, 28), (55, 18));
        assert_eq!(token_grid(28, 28, 1540, 28), (1, 1));
        assert_eq!(token_grid(29, 1, 1540, 28), (2, 1));
    }

    #[test]
    fn tokens_end_with_img_end() {
        let t = image_tokens(&cfg(), 2, 3);
        assert_eq!(t, vec![10, 10, 10, 12, 10, 10, 10, 13]);
    }

    #[test]
    fn token_cap_shrinks_grid() {
        let rgb = vec![128f32; 3 * 600 * 800];
        let p = prepare_rgb255(&rgb, 600, 800, &cfg(), Some(200)).unwrap();
        assert!(p.rows * (p.cols + 1) <= 200, "{}×{}", p.rows, p.cols);
        assert_eq!((p.h, p.w), (p.rows * 28, p.cols * 28));
    }
}
