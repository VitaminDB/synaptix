use std::path::Path;
use std::sync::Mutex;

use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::precision::PrecisionConfig;
use synaptix_core::tensor::Tensor;
use synaptix_llm_common::{DecoderModel, KvCache, WeightSource};
use synaptix_tokenizer::hf::HfTokenizer;
use synaptix_tokenizer::Tokenizer;

use crate::config::Qwen3Config;
use crate::loader::Qwen3Weights;

const DEFAULT_EOD_ID: u32 = 151_643;
const DEFAULT_MAX_TOKENS: usize = 8192;

pub struct Qwen3Embedder {
    model: DecoderModel,
    tokenizer: HfTokenizer,
    config: Qwen3Config,
    device: Device,
    max_tokens: usize,
    eod_id: u32,
    kv: Mutex<Option<KvCache>>,
}

impl Qwen3Embedder {
    pub fn load(
        path: impl AsRef<Path>,
        device: Device,
        dtype: DType,
        max_tokens: Option<usize>,
    ) -> Result<Self, String> {
        let _weights = synaptix_core::device::cuda::WeightsAllocGuard::for_device(device);
        let compute = match (device, dtype) {
            (Device::Cuda(_), DType::F16) => DType::BF16,
            _ => dtype,
        };
        let path = path.as_ref();
        let weights = Qwen3Weights::load(path, device, compute).map_err(|e| e.to_string())?;
        let config = weights.config.clone();
        let tok_bytes = synaptix_io::weights::read_model_file(path, "tokenizer.json")
            .ok_or_else(|| "tokenizer.json: missing".to_string())?;
        let tokenizer = HfTokenizer::from_bytes(&tok_bytes).map_err(|e| e.to_string())?;
        let mut dcfg = config.to_decoder_config();
        if !weights.contains("lm_head.weight") {
            dcfg.tie_word_embeddings = true;
        }
        let max_tok = max_tokens
            .unwrap_or(DEFAULT_MAX_TOKENS)
            .min(dcfg.max_position_embeddings)
            .max(128);
        let precision = PrecisionConfig::dense(compute);
        let model = DecoderModel::build_auto(
            &dcfg,
            &weights,
            device,
            precision.compute,
            precision.attn_w,
            precision.mlp_w,
            precision.lm_head,
            precision.embed,
            max_tok,
        )
        .map_err(|e| e.to_string())?
        .with_kv_cache_dtype(compute);
        let eod_id = tokenizer
            .encode("<|endoftext|>", false)
            .ok()
            .and_then(|e| e.ids.first().copied())
            .or(config.eos_token_id)
            .unwrap_or(DEFAULT_EOD_ID);
        Ok(Self {
            model,
            tokenizer,
            config,
            device,
            max_tokens: max_tok,
            eod_id,
            kv: Mutex::new(None),
        })
    }

    pub fn dim(&self) -> usize {
        self.config.hidden_size
    }

    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    pub fn encode(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, String> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let mut guard = self.kv.lock().map_err(|_| "kv lock poisoned".to_string())?;
        let mut out = Vec::with_capacity(texts.len());
        for text in texts {
            let mut ids = self
                .tokenizer
                .encode(text, false)
                .map_err(|e| e.to_string())?
                .ids;
            let limit = self.max_tokens.saturating_sub(1).max(1);
            if ids.len() > limit {
                ids.truncate(limit);
            }
            if ids.last().copied() != Some(self.eod_id) {
                ids.push(self.eod_id);
            }
            let seq = ids.len();
            let need_cap = seq.next_power_of_two().clamp(512, self.max_tokens);
            let rebuild = match guard.as_ref() {
                None => true,
                Some(kv) => kv.max_seq < seq,
            };
            if rebuild {
                *guard = Some(
                    self.model
                        .make_kv_cache(1, need_cap.max(seq))
                        .map_err(|e| e.to_string())?,
                );
            }
            let kv = guard.as_mut().unwrap();
            kv.reset();
            let input = Tensor::from_vec(ids, vec![1, seq], self.device)
                .map_err(|e| e.to_string())?;
            let hidden = self
                .model
                .forward_trunk(&input, kv)
                .map_err(|e| e.to_string())?;
            let last = self
                .model
                .normed_at(&hidden, seq - 1)
                .map_err(|e| e.to_string())?;
            let mut vec = last
                .to_dtype(DType::F32)
                .and_then(|t| t.flatten_all())
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(|e| e.to_string())?;
            l2_normalize(&mut vec);
            out.push(vec);
        }
        Ok(out)
    }
}

fn l2_normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-12 {
        let inv = 1.0 / norm;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen3_embed_smoke_cuda() {
        let p = Path::new("/home/master/Storage/Нейросети/Модели/embed/qwen3-embedding-0.6b.syn");
        if !p.is_file() {
            return;
        }
        synaptix_kernels_cpu::ensure_registered();
        synaptix_kernels_cuda::ensure_registered();
        let emb = Qwen3Embedder::load(p, Device::Cuda(0), DType::BF16, Some(1024))
            .expect("load qwen3-embedding-0.6b");
        let vecs = emb
            .encode(&[
                "Instruct: retrieve relevant Rust code\nQuery: resolve PE section RVA to file offset",
                "pub fn rva_to_offset(sections: &[Section], rva: u32) -> Option<usize> { None }",
                "fn bake_chocolate_cake(flour: u32, sugar: u32) -> u32 { flour + sugar }",
            ])
            .expect("encode");
        assert_eq!(vecs.len(), 3);
        assert_eq!(vecs[0].len(), emb.dim());
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        let sim_rel = dot(&vecs[0], &vecs[1]);
        let sim_irr = dot(&vecs[0], &vecs[2]);
        eprintln!("[qwen3_embed_smoke_cuda] dim={} sim_rel={sim_rel:.4} sim_irr={sim_irr:.4}", emb.dim());
        assert!(sim_rel.is_finite() && sim_irr.is_finite());
        assert!(sim_rel > sim_irr + 0.15, "relevant={sim_rel} must beat irrelevant={sim_irr}");
    }
}
