//! Картинка → SVG: DeepEncoder, промпт `<bos><image×1057> SVG:`, префилл
//! готовыми эмбеддингами и жадный (по умолчанию) декод общего движка LLM.

use std::path::Path;

use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::grad::no_grad;
use synaptix_core::tensor::Tensor;
use synaptix_llm_common::generate::{GenerationConfig, GenerationStats, StreamSink};
use synaptix_llm_common::{DecoderModel, KvCache};
use synaptix_tokenizer::hf::HfTokenizer;
use synaptix_tokenizer::Tokenizer;

use crate::config::{enc, UsvgConfig};
use crate::encoder::DeepEncoder;
use crate::weights::UsvgWeights;
use crate::UsvgError;

/// Хвост промпта после картинки (README: `"<image> SVG:"`).
pub const PROMPT_TAIL: &str = " SVG:";

pub struct UnlimitedSvg {
    pub encoder: DeepEncoder,
    pub model: DecoderModel,
    pub tokenizer: HfTokenizer,
    pub config: UsvgConfig,
    pub device: Device,
    pub dtype: DType,
}

/// Параметры генерации по умолчанию — как в README (жадно, до 30 000 токенов).
pub fn default_generation() -> GenerationConfig {
    GenerationConfig { max_new_tokens: 30_000, ..Default::default() }
}

impl UnlimitedSvg {
    pub fn load(path: impl AsRef<Path>, device: Device, dtype: DType) -> Result<Self, UsvgError> {
        Self::load_with(path, device, dtype, dtype)
    }

    /// Как [`Self::load`], но с отдельным форматом весов MLP/экспертов
    /// декодера (`MXFP8`/`NVFP4` квантуются при загрузке; тогда шаг декода
    /// идёт целиком на карте и захватывается CUDA-графом).
    pub fn load_with(path: impl AsRef<Path>, device: Device, dtype: DType, mlp_w: DType) -> Result<Self, UsvgError> {
        let path = path.as_ref();
        let _weights_pool = synaptix_core::device::cuda::WeightsAllocGuard::for_device(device);
        let weights = UsvgWeights::open(path, device)?;
        let cfg = weights.file("config.json").ok_or_else(|| UsvgError::Load("config.json: нет в бандле".into()))?;
        let config = UsvgConfig::from_json(&cfg).map_err(UsvgError::Load)?;
        let tok = weights.file("tokenizer.json").ok_or_else(|| UsvgError::Load("tokenizer.json: нет в бандле".into()))?;
        let tokenizer = HfTokenizer::from_bytes(&tok).map_err(|e| UsvgError::Load(format!("tokenizer.json: {e}")))?;
        let encoder = DeepEncoder::load(&weights, device, dtype)?;
        let dcfg = config.decoder_config();
        let model = DecoderModel::build(&dcfg, &weights, device, dtype, dtype, mlp_w, dtype, dtype, dcfg.max_position_embeddings)
            .map_err(|e| UsvgError::Load(format!("декодер: {e}")))?;
        Ok(Self { encoder, model, tokenizer, config, device, dtype })
    }

    /// Токены промпта: `bos`, 1057 мест картинки, `" SVG:"`.
    pub fn prompt_ids(&self) -> Result<Vec<u32>, UsvgError> {
        let tail = self.tokenizer.encode(PROMPT_TAIL, false).map_err(|e| UsvgError::Tokenize(e.to_string()))?;
        let mut ids = Vec::with_capacity(2 + DeepEncoder::token_count() + tail.ids.len());
        ids.push(enc::BOS_ID);
        ids.extend(std::iter::repeat_n(enc::IMAGE_TOKEN_ID, DeepEncoder::token_count()));
        ids.extend_from_slice(&tail.ids);
        Ok(ids)
    }

    /// Эмбеддинги промпта `[1, L, H]` с подставленной картинкой.
    pub fn prompt_embeds(&self, ids: &[u32], image: &Tensor) -> Result<Tensor, UsvgError> {
        let f = |e: synaptix_core::error::SynaptixError| UsvgError::Forward(e.to_string());
        let n_img = image.dims()[0];
        let t = Tensor::from_vec(ids.to_vec(), vec![1usize, ids.len()], self.device).map_err(f)?;
        let emb = self.model.embed_ids(&t).map_err(|e| UsvgError::Forward(e.to_string()))?;
        let h = emb.dims()[2];
        let emb = emb.reshape(vec![ids.len(), h]).map_err(f)?;
        let img = image.to_dtype(emb.dtype()).map_err(f)?;
        let head = emb.narrow(0, 0, 1).and_then(|t| t.contiguous()).map_err(f)?;
        let tail = emb.narrow(0, 1 + n_img, ids.len() - 1 - n_img).and_then(|t| t.contiguous()).map_err(f)?;
        let all = Tensor::cat(&[&head, &img, &tail], 0).map_err(f)?;
        all.reshape(vec![1, ids.len(), h]).map_err(f)
    }

    /// Полный проход: нормированная картинка `[3, 2048, 2048]` → токены ответа.
    pub fn generate(
        &self,
        pixels: &[f32],
        cfg: &GenerationConfig,
        sink: &mut dyn StreamSink,
    ) -> Result<(Vec<u32>, GenerationStats), UsvgError> {
        let image = no_grad(|| self.encoder.encode(pixels))?;
        self.generate_from_image(&image, cfg, sink)
    }

    /// Генерация по готовым эмбеддингам картинки `[1057, 1280]`.
    pub fn generate_from_image(
        &self,
        image: &Tensor,
        cfg: &GenerationConfig,
        sink: &mut dyn StreamSink,
    ) -> Result<(Vec<u32>, GenerationStats), UsvgError> {
        let ids = self.prompt_ids()?;
        let mut cfg = cfg.clone();
        if cfg.eos_token_id.is_none() && cfg.eos_token_ids.is_empty() {
            cfg.eos_token_id = Some(self.config.language.eos_token_id.unwrap_or(enc::EOS_ID));
        }
        let max_seq = (ids.len() + cfg.max_new_tokens).min(self.config.language.max_position_embeddings);
        cfg.max_new_tokens = cfg.max_new_tokens.min(max_seq - ids.len());
        let mut kv = self.model.make_kv_cache(1, max_seq).map_err(|e| UsvgError::Forward(e.to_string()))?;
        let t_pre = std::time::Instant::now();
        self.prefill_image(&mut kv, &ids, image)?;
        let pre_ms = t_pre.elapsed().as_millis();
        // `SYN_USVG_GRAPH=0` — шаг декода без CUDA-графа (сверка путей).
        let graph_off = std::env::var("SYN_USVG_GRAPH").as_deref() == Ok("0");
        let run = if !graph_off && self.model.graph_decode_supported() {
            synaptix_llm_common::generate::generate_graph_streaming_resume
        } else {
            synaptix_llm_common::generate::generate_streaming_resume
        };
        let (out, mut stats) = run(&self.model, &mut kv, &ids, &cfg, sink).map_err(|e| UsvgError::Forward(e.to_string()))?;
        // Префилл картинки идёт до общего генератора — в замер входит весь.
        stats.prefill_ms += pre_ms;
        Ok((out, stats))
    }

    /// Префилл всего промпта, кроме последнего токена (его досчитывает
    /// общий генератор и берёт из него логиты первого шага).
    pub fn prefill_image(&self, kv: &mut KvCache, ids: &[u32], image: &Tensor) -> Result<(), UsvgError> {
        let f = |e: synaptix_core::error::SynaptixError| UsvgError::Forward(e.to_string());
        let emb = self.prompt_embeds(ids, image)?;
        let n = ids.len() - 1;
        let part = emb.narrow(1, 0, n).and_then(|t| t.contiguous()).map_err(f)?;
        kv.seq_len = 0;
        no_grad(|| self.model.forward_from_hidden(&part, kv)).map_err(|e| UsvgError::Forward(e.to_string()))?;
        kv.seq_len = n;
        Ok(())
    }

    /// Логиты последнего токена промпта (для сверки с эталоном).
    pub fn prompt_logits(&self, image: &Tensor) -> Result<Tensor, UsvgError> {
        let ids = self.prompt_ids()?;
        let mut kv = self.model.make_kv_cache(1, ids.len() + 1).map_err(|e| UsvgError::Forward(e.to_string()))?;
        let emb = self.prompt_embeds(&ids, image)?;
        let h = no_grad(|| self.model.forward_from_hidden(&emb, &mut kv)).map_err(|e| UsvgError::Forward(e.to_string()))?;
        self.model.head_at(&h, h.dims()[1] - 1).map_err(|e| UsvgError::Forward(e.to_string()))
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, UsvgError> {
        let ids: Vec<u32> = ids.iter().copied().filter(|&t| t != enc::EOS_ID).collect();
        self.tokenizer.decode(&ids, false).map_err(|e| UsvgError::Tokenize(e.to_string()))
    }
}

/// Первый законченный `<svg …>…</svg>` в ответе (как `re.search(r"<svg\b.*?</svg>")`).
pub fn extract_svg(text: &str) -> Option<&str> {
    let mut from = 0;
    while let Some(i) = text[from..].find("<svg") {
        let start = from + i;
        let next = text[start + 4..].chars().next();
        if next.is_some_and(|c| c.is_alphanumeric() || c == '_') {
            from = start + 4;
            continue;
        }
        let end = text[start..].find("</svg>")?;
        return Some(&text[start..start + end + 6]);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::extract_svg;

    #[test]
    fn extracts_first_svg() {
        let t = "x <svgfoo> <svg width=\"1\"><g/></svg> tail </svg>";
        assert_eq!(extract_svg(t), Some("<svg width=\"1\"><g/></svg>"));
        assert_eq!(extract_svg("<svg>unterminated"), None);
    }
}
