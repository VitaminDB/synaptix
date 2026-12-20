//! Стадии Ideogram 4.6 dev для нодовых пайплайнов: промпт → условие,
//! референсы → токены, загрузка DiT, денойз, VAE decode.
//!
//! [`IdeogramModel`] держит источник, конфиги и токенайзер; энкодер живёт
//! только на время кодирования, VAE — на время кода/декода. DiT
//! возвращается вызывающему — его можно держать между прогонами.
//!
//! Последовательность одного прохода (`_build_inputs`): `[текст] [референсы]
//! [латент]`. Координаты MRoPE: текст `(i, i, i)`; референсы — сетки
//! Qwen-VL подряд сразу после текста (каждая следующая на `1 + max(gh, gw)`
//! дальше); латент — `(0, h, w) + 65536`.

use std::path::Path;

use synaptix_core::{device::Device, dtype::DType, tensor::Tensor};
use synaptix_diffusion::schedulers::randn_seeded;
use synaptix_image_flux2::config::{Flux2VaeConfig, TextEncoderArch, TextEncoderConfig};
use synaptix_image_flux2::memory;
use synaptix_image_flux2::source::{Flux2Source, TEXT_ENCODER, TRANSFORMER, VAE};
use synaptix_image_flux2::text_encoder::{PromptTokens, TextEncoder};
use synaptix_ops::rng::Philox4x32;
use synaptix_tokenizer::{HfTokenizer, Tokenizer};

use crate::config::{
    check_image_size, snap_reference_size, IdeogramConfig, ACTIVATION_LAYERS, DEFAULT_STEPS, IMAGE_POSITION_OFFSET,
    MAX_REFERENCE_TOKENS, MAX_TEXT_TOKENS, MIN_IMAGE_SIDE, OUT_PX, REF_PX, SCHEDULE_ALPHA, SCHEDULE_MU, SCHEDULE_STD,
};
use crate::schedule::LogitNormalSchedule;
use crate::transformer::{build_rope, IdeogramTransformer, Inputs, Placement, Pos};
use crate::{vae, IdeogramError, Result};

/// Закодированный промпт: склейка 13 слоёв энкодера `[Lt, 53248]` (BF16,
/// CPU). `edit` — промпт закодирован для правки (без `assistant`-хвоста):
/// шаблон зависит от наличия референсов.
#[derive(Clone)]
pub struct IdeogramConditioning {
    pub features: Tensor,
    pub edit: bool,
}

impl std::fmt::Debug for IdeogramConditioning {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "IdeogramConditioning({:?}, edit={})", self.features.dims(), self.edit)
    }
}

impl IdeogramConditioning {
    pub fn num_tokens(&self) -> usize {
        self.features.dims()[0]
    }
}

/// Референсы для правки: токены подряд `[N, 512]` (F32, CPU) и сетки
/// `(gh, gw)` по порядку.
#[derive(Clone)]
pub struct IdeogramReferences {
    pub tokens: Tensor,
    pub grids: Vec<(usize, usize)>,
}

impl std::fmt::Debug for IdeogramReferences {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "IdeogramReferences({} шт., {} токенов)", self.grids.len(), self.num_tokens())
    }
}

impl IdeogramReferences {
    /// Склеить референсы по порядку (цепочка правок).
    pub fn join(parts: &[&IdeogramReferences]) -> Result<Self> {
        let parts: Vec<&IdeogramReferences> = parts.iter().copied().filter(|p| !p.grids.is_empty()).collect();
        if parts.is_empty() {
            return Err(IdeogramError::Config("нет референсных картинок".into()));
        }
        let t: Vec<&Tensor> = parts.iter().map(|p| &p.tokens).collect();
        let r = Self { tokens: Tensor::cat(&t, 0)?, grids: parts.iter().flat_map(|p| p.grids.iter().copied()).collect() };
        r.check_budget()?;
        Ok(r)
    }

    pub fn len(&self) -> usize {
        self.grids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.grids.is_empty()
    }

    pub fn num_tokens(&self) -> usize {
        self.grids.iter().map(|(h, w)| h * w).sum()
    }

    /// Размер первого референса в пикселях (после приведения к сетке).
    pub fn first_size(&self) -> Option<(usize, usize)> {
        self.grids.first().map(|&(h, w)| (w * REF_PX, h * REF_PX))
    }

    fn check_budget(&self) -> Result<()> {
        let n = self.num_tokens();
        if n > MAX_REFERENCE_TOKENS {
            return Err(IdeogramError::Config(format!(
                "референсы занимают {n} токенов — больше предела {MAX_REFERENCE_TOKENS}; уменьшите картинки"
            )));
        }
        Ok(())
    }

    /// Координаты токенов референсов (`_reference_position_ids`).
    pub fn positions(&self, start: u32) -> Vec<Pos> {
        let mut out = Vec::with_capacity(self.num_tokens());
        let mut next = 0u32;
        for &(gh, gw) in &self.grids {
            let off = next + 1;
            for h in 0..gh as u32 {
                for w in 0..gw as u32 {
                    out.push([off, h + off, w + off]);
                }
            }
            next = off + gh.max(gw) as u32;
        }
        // Сдвиг: минимум (начало первой сетки) ложится на `start`.
        let min = out.iter().map(|p| p[0].min(p[1]).min(p[2])).min().unwrap_or(0);
        for p in &mut out {
            for v in p.iter_mut() {
                *v = *v - min + start;
            }
        }
        out
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SampleParams {
    pub width: usize,
    pub height: usize,
    pub steps: usize,
    pub seed: u64,
}

impl Default for SampleParams {
    fn default() -> Self {
        Self { width: 1024, height: 1024, steps: DEFAULT_STEPS, seed: 0 }
    }
}

/// Размер, к которому приводится референс перед VAE.
pub fn reference_size(w: usize, h: usize) -> (usize, usize) {
    snap_reference_size(w, h)
}

/// Размеры набора референсов перед VAE с учётом общего предела
/// [`MAX_REFERENCE_TOKENS`]: число картинок не ограничено, но крупные фото
/// (12 Мп — ~11,8 тыс. токенов) вдвоём в предел не влезают. Если сумма
/// больше предела, уменьшаются только самые крупные — до общей наибольшей
/// площади, при которой набор влезает; мелкие остаются как есть.
pub fn reference_sizes(sizes: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let tokens = |(w, h): (usize, usize)| (w / REF_PX) * (h / REF_PX);
    let snapped: Vec<(usize, usize)> = sizes.iter().map(|&(w, h)| snap_reference_size(w, h)).collect();
    if snapped.iter().map(|&s| tokens(s)).sum::<usize>() <= MAX_REFERENCE_TOKENS {
        return snapped;
    }
    let capped = |cap: usize| -> Vec<(usize, usize)> {
        snapped
            .iter()
            .map(|&(w, h)| {
                let t = tokens((w, h));
                if t <= cap {
                    return (w, h);
                }
                let k = (cap as f64 / t as f64).sqrt();
                let snap = |v: usize| ((v as f64 * k) as usize / REF_PX * REF_PX).max(REF_PX);
                (snap(w), snap(h))
            })
            .collect()
    };
    let fits = |cap: usize| capped(cap).iter().map(|&s| tokens(s)).sum::<usize>() <= MAX_REFERENCE_TOKENS;
    let (mut lo, mut hi) = (1usize, snapped.iter().map(|&s| tokens(s)).max().unwrap_or(1));
    while lo < hi {
        let mid = (lo + hi + 1) / 2;
        if fits(mid) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    capped(lo)
}

pub use crate::config::snap_side;

pub struct IdeogramModel {
    source: Flux2Source,
    device: Device,
    compute: DType,
    quant: DType,
    config: IdeogramConfig,
    te_config: TextEncoderConfig,
    vae_config: Flux2VaeConfig,
    tokenizer: HfTokenizer,
    memory: Placement,
}

impl IdeogramModel {
    /// Открыть модель: `.syn`-бандл или каталог diffusers. Читает конфиги и
    /// токенайзер, веса не трогает. `compute` — активации DiT (BF16 на
    /// CUDA), `quant` — веса блоков DiT: MXFP8/NVFP4 или плотные.
    pub fn open(path: impl AsRef<Path>, device: Device, compute: DType, quant: DType) -> Result<Self> {
        let source = Flux2Source::open(path).map_err(|e| IdeogramError::Load(e.to_string()))?;
        for c in [TRANSFORMER, TEXT_ENCODER, VAE] {
            if !source.has_component(c) {
                return Err(IdeogramError::Load(format!(
                    "{}: нет компонента `{c}` — нужна раскладка diffusers (transformer/, text_encoder/, vae/)",
                    source.path().display()
                )));
            }
        }
        let rd = |p: &str| source.read(p).map_err(|e| IdeogramError::Load(e.to_string()));
        let config = IdeogramConfig::from_json(&rd("transformer/config.json")?)?;
        let te_config = TextEncoderConfig::from_json(&rd("text_encoder/config.json")?)
            .map_err(|e| IdeogramError::Config(e.to_string()))?;
        if te_config.arch != TextEncoderArch::Qwen3Vl {
            return Err(IdeogramError::Config(format!("энкодер текста {:?}, ожидается Qwen3-VL", te_config.arch)));
        }
        if te_config.hidden != config.text_hidden() || te_config.num_layers <= *ACTIVATION_LAYERS.last().unwrap() {
            return Err(IdeogramError::Config(format!(
                "энкодер {} слоёв × {} не подходит под условие {}",
                te_config.num_layers, te_config.hidden, config.llm_features_dim
            )));
        }
        let vae_config =
            Flux2VaeConfig::from_json(&rd("vae/config.json")?).map_err(|e| IdeogramError::Config(e.to_string()))?;
        let tokenizer = HfTokenizer::from_bytes(&rd("tokenizer/tokenizer.json")?)
            .map_err(|e| IdeogramError::Tokenizer(e.to_string()))?;
        let compute = if device.is_cuda() { compute } else { DType::F32 };
        Ok(Self { source, device, compute, quant, config, te_config, vae_config, tokenizer, memory: Placement::Auto })
    }

    /// Где держать блоки DiT (по умолчанию — по свободной VRAM).
    pub fn with_memory(mut self, mode: Placement) -> Self {
        self.memory = mode;
        self
    }

    /// Токенов в проходе DiT: текст + референсы + латент.
    pub fn tokens_for(width: usize, height: usize, ref_tokens: usize, text_tokens: usize) -> usize {
        text_tokens + ref_tokens + (snap_side(width) / OUT_PX) * (snap_side(height) / OUT_PX)
    }

    pub fn config(&self) -> &IdeogramConfig {
        &self.config
    }

    pub fn device(&self) -> Device {
        self.device
    }

    pub fn source(&self) -> &Flux2Source {
        &self.source
    }

    fn encoder_dtype(&self) -> DType {
        if self.device.is_cuda() {
            DType::BF16
        } else {
            DType::F32
        }
    }

    /// Токены промпта (`_tokenize`): шаблон чата без системного сообщения;
    /// у картинки по тексту — с началом ответа ассистента, у правки — без.
    pub fn tokenize(&self, prompt: &str, edit: bool) -> Result<Vec<u32>> {
        let mut text = format!("<|im_start|>user\n{prompt}<|im_end|>\n");
        if !edit {
            text.push_str("<|im_start|>assistant\n");
        }
        let ids = self.tokenizer.encode(&text, false).map_err(|e| IdeogramError::Tokenizer(e.to_string()))?.ids;
        if ids.len() > MAX_TEXT_TOKENS {
            return Err(IdeogramError::Config(format!(
                "промпт — {} токенов, больше предела {MAX_TEXT_TOKENS}",
                ids.len()
            )));
        }
        Ok(ids)
    }

    /// Промпт → условие. `edit` — будут ли референсы (меняет шаблон).
    pub fn encode_prompt(&self, prompt: &str, edit: bool) -> Result<IdeogramConditioning> {
        let _ng = synaptix_core::grad::NoGradGuard::new();
        crate::caption::check_prompt(prompt).map_err(IdeogramError::Config)?;
        let dev = self.device;
        memory::release_pools(dev);
        let ids = self.tokenize(prompt, edit)?;
        let s = ids.len();
        // Индексы HF-цикла → индексы снятия `TextEncoder` (0 — эмбеддинги).
        let taps: Vec<usize> = ACTIVATION_LAYERS.iter().map(|i| i + 1).collect();
        let run = *taps.last().unwrap();
        let w = self.source.weights(TEXT_ENCODER).map_err(|e| IdeogramError::Load(e.to_string()))?;
        let t0 = std::time::Instant::now();
        // Квантованный бандл: матрицы энкодера так и остаются квантованными.
        let q = w.stored_quant();
        let enc = TextEncoder::build_quant(w, self.te_config.clone(), run, dev, self.encoder_dtype(), q)?;
        let joined = enc.encode(&PromptTokens { ids, real: 0..s }, &taps)?; // [1, S, 13·H]
        let resident = enc.resident_layers();
        drop(enc);
        // `torch.stack(…).permute(1,2,3,0)`: признак `h·13 + слой`.
        let (n, hd) = (taps.len(), self.te_config.hidden);
        let features = joined
            .reshape((s, n, hd))?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((s, n * hd))?
            .to_dtype(DType::BF16)?
            .to_device(Device::Cpu)?;
        drop(joined);
        eprintln!(
            "[ideogram] промпт ({s} токенов) закодирован за {:.1} с ({resident} из {run} слоёв энкодера на карте)",
            t0.elapsed().as_secs_f64()
        );
        memory::release_pools(dev);
        Ok(IdeogramConditioning { features, edit })
    }

    /// Референсы (каждый `[3, H, W]` в [0, 1], стороны кратны 32 — см.
    /// [`reference_size`]) → токены.
    pub fn encode_references(&self, images: &[Tensor]) -> Result<IdeogramReferences> {
        let _ng = synaptix_core::grad::NoGradGuard::new();
        if images.is_empty() {
            return Err(IdeogramError::Config("нет референсных картинок".into()));
        }
        memory::release_pools(self.device);
        let w = self.source.weights(VAE).map_err(|e| IdeogramError::Load(e.to_string()))?;
        let mut tokens = Vec::with_capacity(images.len());
        let mut grids = Vec::with_capacity(images.len());
        for (i, img) in images.iter().enumerate() {
            let d = img.dims();
            if d.len() != 3 || d[0] != 3 || d[1] % REF_PX != 0 || d[2] % REF_PX != 0 {
                return Err(IdeogramError::Config(format!(
                    "референс {i}: нужен [3, H, W] со сторонами кратными {REF_PX}, пришло {d:?}"
                )));
            }
            check_image_size(&format!("референс {i}"), d[2], d[1])?;
            let (t, g) = vae::encode_reference(&w, &self.vae_config, self.device, img)?;
            tokens.push(t.to_device(Device::Cpu)?);
            grids.push(g);
        }
        let t: Vec<&Tensor> = tokens.iter().collect();
        let r = IdeogramReferences { tokens: Tensor::cat(&t, 0)?, grids };
        r.check_budget()?;
        Ok(r)
    }

    /// Улучшатель промпта («magic prompt»): развернуть простой промпт в
    /// JSON-описание. `None` — улучшатель не нужен (промпт уже JSON) или его
    /// бандла нет рядом (см. [`crate::magic::MagicPrompt::locate`]).
    /// `references` — исходные картинки правки `[3, H, W]` в [0, 1].
    pub fn expand_prompt(
        &self,
        prompt: &str,
        aspect: (usize, usize),
        references: &[Tensor],
        seed: u64,
    ) -> Result<Option<crate::magic::Expansion>> {
        use crate::magic::{MagicPrompt, SystemPrompts, SYSTEM_PROMPTS};
        if prompt.trim_start().starts_with('{') {
            return Ok(None);
        }
        let Some(path) = MagicPrompt::locate(self.source.path()) else {
            return Ok(None);
        };
        let prompts = SystemPrompts::from_json(&self.source.read(SYSTEM_PROMPTS).map_err(|e| IdeogramError::Load(e.to_string()))?)?;
        memory::release_pools(self.device);
        let out = {
            let mp = MagicPrompt::open(&path, prompts, self.device)?;
            let ar = crate::caption::lowest_terms_aspect(aspect.0.max(1), aspect.1.max(1));
            mp.expand(prompt, &ar, references, seed)?
        };
        memory::release_pools(self.device);
        Ok(Some(out))
    }

    /// Есть ли рядом бандл улучшателя промпта.
    pub fn has_magic_prompt(&self) -> bool {
        crate::magic::MagicPrompt::locate(self.source.path()).is_some()
    }

    /// Загрузить DiT под проход в `tokens` токенов (см. [`Self::tokens_for`]).
    pub fn load_transformer(&self, tokens: usize) -> Result<IdeogramTransformer> {
        memory::release_pools(self.device);
        let w = self.source.weights(TRANSFORMER).map_err(|e| IdeogramError::Load(e.to_string()))?;
        let t0 = std::time::Instant::now();
        let t = IdeogramTransformer::load(&w, &self.config, self.device, self.compute, self.quant, self.memory, tokens)?;
        let (on, host) = t.residency();
        eprintln!(
            "[ideogram] DiT {:?}/{:?} загружен за {:.1} с: блоков на карте {on}, на хосте {host}",
            t.quant(),
            t.compute_dtype(),
            t0.elapsed().as_secs_f64()
        );
        synaptix_core::gen_status::blocks(on, on + host);
        synaptix_core::gen_status::phase("денойз");
        memory::release_pools(self.device);
        Ok(t)
    }

    /// Размер выхода по умолчанию: у правки — пропорции первого референса,
    /// но не больше 1024² по площади (фото с телефона в полный размер — минуты
    /// денойза и нехватка памяти в VAE; к размеру исходника выход и так
    /// приводится после декодера), иначе 1024×1024.
    pub fn default_size(refs: Option<&IdeogramReferences>) -> (usize, usize) {
        const MAX_AREA: f64 = 1024.0 * 1024.0;
        let Some((w, h)) = refs.and_then(|r| r.first_size()) else { return (1024, 1024) };
        let k = (MAX_AREA / (w * h).max(1) as f64).sqrt().min(1.0);
        (((w as f64 * k) as usize).max(MIN_IMAGE_SIDE), ((h as f64 * k) as usize).max(MIN_IMAGE_SIDE))
    }

    /// Денойз → латент `[1, gh, gw, 128]` (F32, CPU). `noise` — заданный шум
    /// `[gh·gw, 128]` вместо сгенерированного по `seed` (для сверки с
    /// эталоном). `progress(шаг, всего)` → `false` прерывает.
    pub fn sample(
        &self,
        transformer: &IdeogramTransformer,
        cond: &IdeogramConditioning,
        refs: Option<&IdeogramReferences>,
        noise: Option<&Tensor>,
        p: &SampleParams,
        progress: &mut dyn FnMut(usize, usize) -> bool,
    ) -> Result<Tensor> {
        self.run(transformer, cond, refs, noise, p, None, progress)
    }

    /// Только первые `limit` шагов расписания на `p.steps` (для сверки).
    pub fn sample_steps(
        &self,
        transformer: &IdeogramTransformer,
        cond: &IdeogramConditioning,
        refs: Option<&IdeogramReferences>,
        noise: Option<&Tensor>,
        p: &SampleParams,
        limit: usize,
    ) -> Result<Tensor> {
        self.run(transformer, cond, refs, noise, p, Some(limit), &mut |_, _| true)
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        transformer: &IdeogramTransformer,
        cond: &IdeogramConditioning,
        refs: Option<&IdeogramReferences>,
        noise: Option<&Tensor>,
        p: &SampleParams,
        limit: Option<usize>,
        progress: &mut dyn FnMut(usize, usize) -> bool,
    ) -> Result<Tensor> {
        let _ng = synaptix_core::grad::NoGradGuard::new();
        let dev = self.device;
        let dt = transformer.compute_dtype();
        if p.width % OUT_PX != 0 || p.height % OUT_PX != 0 {
            return Err(IdeogramError::Config(format!("стороны выхода должны быть кратны {OUT_PX}: {}×{}", p.width, p.height)));
        }
        check_image_size("картинка", p.width, p.height)?;
        let refs = refs.filter(|r| !r.is_empty());
        if cond.edit != refs.is_some() {
            return Err(IdeogramError::Config(
                "условие закодировано для другого режима (правка/картинка по тексту) — перекодируйте промпт".into(),
            ));
        }
        let (gh, gw) = (p.height / OUT_PX, p.width / OUT_PX);
        let lo = gh * gw;
        let ch = self.config.in_channels;

        let mut z = match noise {
            Some(n) => n.to_device(dev)?.to_dtype(DType::F32)?.reshape((lo, ch))?,
            None => {
                let mut rng = Philox4x32::new(p.seed);
                randn_seeded(&[lo, ch], dev, &mut rng)?
            }
        };

        // Координаты: текст, референсы, латент.
        let lt = cond.num_tokens();
        let mut pos: Vec<Pos> = (0..lt as u32).map(|i| [i, i, i]).collect();
        if let Some(r) = refs {
            pos.extend(r.positions(lt as u32));
        }
        for h in 0..gh as u32 {
            for w in 0..gw as u32 {
                pos.push([IMAGE_POSITION_OFFSET, h + IMAGE_POSITION_OFFSET, w + IMAGE_POSITION_OFFSET]);
            }
        }
        let cfg = &self.config;
        let (cos, sin) = build_rope(&pos, cfg.head_dim, cfg.rope_theta, cfg.mrope_section, dev)?;
        let text = cond.features.to_device(dev)?.to_dtype(dt)?;
        let ref_tokens = match refs {
            Some(r) => Some(r.tokens.to_device(dev)?.to_dtype(dt)?),
            None => None,
        };

        let sched = LogitNormalSchedule::for_resolution(p.width, p.height, SCHEDULE_MU, SCHEDULE_STD, SCHEDULE_ALPHA);
        let mut steps = sched.steps(p.steps.max(1));
        if let Some(l) = limit {
            steps.truncate(l);
        }
        let total = steps.len();
        let t0 = std::time::Instant::now();
        for (k, &(t, s)) in steps.iter().enumerate() {
            let inp = Inputs { text: &text, refs: ref_tokens.as_ref(), latent: &z, cos: &cos, sin: &sin };
            let v = transformer.forward(t, &inp)?;
            z = z.add(&v.mul_scalar(s - t)?)?;
            if !progress(k + 1, total) && k + 1 < total {
                return Err(IdeogramError::Cancelled);
            }
        }
        eprintln!(
            "[ideogram] денойз {total} шагов {}×{}{} за {:.1} с",
            p.width,
            p.height,
            refs.map(|r| format!(" + {} реф. ({} ток.)", r.len(), r.num_tokens())).unwrap_or_default(),
            t0.elapsed().as_secs_f64()
        );
        let out = z.reshape((1, gh, gw, ch))?.to_device(Device::Cpu)?;
        drop(z);
        memory::release_pools(dev);
        Ok(out)
    }

    /// Латент `[1, gh, gw, 128]` → картинка `[3, 16gh, 16gw]` F32 в [0, 1]
    /// (CPU).
    pub fn decode(&self, latent: &Tensor) -> Result<Tensor> {
        let _ng = synaptix_core::grad::NoGradGuard::new();
        memory::release_pools(self.device);
        let w = self.source.weights(VAE).map_err(|e| IdeogramError::Load(e.to_string()))?;
        Ok(vae::decode(&w, &self.vae_config, self.device, latent)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_size_caps_area_keeps_aspect() {
        let refs = |w: usize, h: usize| IdeogramReferences { tokens: Tensor::zeros((1, 512), DType::F32, Device::Cpu).unwrap(), grids: vec![(h / REF_PX, w / REF_PX)] };
        let (w, h) = IdeogramModel::default_size(Some(&refs(4320, 3232)));
        assert!(w * h <= 1024 * 1024 && w * h > 1000 * 1000, "{w}×{h}");
        assert!((w as f64 / h as f64 - 4320.0 / 3232.0).abs() < 0.01);
        assert_eq!(IdeogramModel::default_size(Some(&refs(640, 480))), (640, 480));
        assert_eq!(IdeogramModel::default_size(None), (1024, 1024));
    }

    #[test]
    fn reference_sizes_fit_token_budget() {
        let tok = |v: &[(usize, usize)]| v.iter().map(|&(w, h)| (w / REF_PX) * (h / REF_PX)).sum::<usize>();
        // пять по 2048² — ровно предел, не трогаются
        let five = reference_sizes(&[(2048, 2048); 5]);
        assert_eq!(five, vec![(2048, 2048); 5]);
        // три фото 12 Мп и одна маленькая: крупные ужаты поровну, маленькая цела
        let v = reference_sizes(&[(4032, 3024), (4032, 3024), (4032, 3024), (512, 512)]);
        assert!(tok(&v) <= MAX_REFERENCE_TOKENS, "{v:?}");
        assert!(tok(&v) > MAX_REFERENCE_TOKENS * 9 / 10, "{v:?}");
        assert_eq!(v[3], (512, 512));
        assert_eq!(v[0], v[1]);
        let (w, h) = v[0];
        assert!((w as f64 / h as f64 - 4.0 / 3.0).abs() < 0.05, "пропорции сохранены: {v:?}");
        // десять по 2048² — все ужаты, предел не превышен
        assert!(tok(&reference_sizes(&[(2048, 2048); 10])) <= MAX_REFERENCE_TOKENS);
    }

    #[test]
    fn reference_positions_follow_qwen_vl() {
        let r = IdeogramReferences { tokens: Tensor::zeros((6 + 4, 512), DType::F32, Device::Cpu).unwrap(), grids: vec![(2, 3), (2, 2)] };
        let p = r.positions(10);
        assert_eq!(p.len(), 10);
        // первая сетка начинается ровно с позиции текста
        assert_eq!(p[0], [10, 10, 10]);
        assert_eq!(p[5], [10, 11, 12]);
        // вторая: off = 1 + max(2,3) + 1 = 5 → +4 от первой
        assert_eq!(p[6], [14, 14, 14]);
        assert_eq!(p[9], [14, 15, 15]);
    }
}
