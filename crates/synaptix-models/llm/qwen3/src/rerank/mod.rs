use std::path::Path;
use std::sync::Mutex;

use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::precision::PrecisionConfig;
use synaptix_core::tensor::Tensor;
use synaptix_llm_common::{DecoderModel, KvCache};
use synaptix_tokenizer::hf::HfTokenizer;
use synaptix_tokenizer::Tokenizer;

use crate::loader::Qwen3Weights;

const DEFAULT_INSTRUCT: &str =
    "Given a web search query, retrieve relevant passages that answer the query";
const PREFIX: &str = "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n";
const SUFFIX: &str = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
const DEFAULT_MAX_TOKENS: usize = 8192;

pub struct Qwen3Reranker {
    model: DecoderModel,
    tokenizer: HfTokenizer,
    device: Device,
    max_tokens: usize,
    yes_id: usize,
    no_id: usize,
    prefix_ids: Vec<u32>,
    suffix_ids: Vec<u32>,
    kv: Mutex<Option<KvCache>>,
}

impl Qwen3Reranker {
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
        let dcfg = config.to_decoder_config();
        let max_tok = max_tokens
            .unwrap_or(DEFAULT_MAX_TOKENS)
            .min(dcfg.max_position_embeddings)
            .max(256);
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
        let yes_ids = tokenizer
            .encode("yes", false)
            .map_err(|e| e.to_string())?
            .ids;
        let no_ids = tokenizer
            .encode("no", false)
            .map_err(|e| e.to_string())?
            .ids;
        let yes_id = *yes_ids.last().ok_or_else(|| "missing yes token".to_string())? as usize;
        let no_id = *no_ids.last().ok_or_else(|| "missing no token".to_string())? as usize;
        let prefix_ids = tokenizer
            .encode(PREFIX, false)
            .map_err(|e| e.to_string())?
            .ids;
        let suffix_ids = tokenizer
            .encode(SUFFIX, false)
            .map_err(|e| e.to_string())?
            .ids;
        Ok(Self {
            model,
            tokenizer,
            device,
            max_tokens: max_tok,
            yes_id,
            no_id,
            prefix_ids,
            suffix_ids,
            kv: Mutex::new(None),
        })
    }

    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    pub fn set_max_tokens(&mut self, max_tokens: usize) {
        self.max_tokens = max_tokens.clamp(256, self.model.config.max_position_embeddings);
    }

    pub fn score_pairs(&self, pairs: &[(&str, &str)]) -> Result<Vec<f32>, String> {
        if pairs.is_empty() {
            return Ok(Vec::new());
        }
        let mut guard = self.kv.lock().map_err(|_| "kv lock poisoned".to_string())?;
        let mut scores = Vec::with_capacity(pairs.len());
        let overhead = self.prefix_ids.len() + self.suffix_ids.len();
        let body_budget = self.max_tokens.saturating_sub(overhead).max(64);
        for (query, doc) in pairs {
            let head_text = if query.trim_start().starts_with("<Instruct>:") {
                format!("{query}\n<Document>: ")
            } else {
                format!("<Instruct>: {DEFAULT_INSTRUCT}\n<Query>: {query}\n<Document>: ")
            };
            let mut head_ids = self
                .tokenizer
                .encode(&head_text, false)
                .map_err(|e| e.to_string())?
                .ids;
            let max_head = body_budget / 2;
            if head_ids.len() > max_head {
                head_ids.truncate(max_head);
            }
            let doc_budget = body_budget.saturating_sub(head_ids.len()).max(32);
            let mut doc_ids = self
                .tokenizer
                .encode(doc, false)
                .map_err(|e| e.to_string())?
                .ids;
            if doc_ids.len() > doc_budget {
                doc_ids.truncate(doc_budget);
            }
            let mut ids =
                Vec::with_capacity(overhead + head_ids.len() + doc_ids.len());
            ids.extend_from_slice(&self.prefix_ids);
            ids.extend_from_slice(&head_ids);
            ids.extend_from_slice(&doc_ids);
            ids.extend_from_slice(&self.suffix_ids);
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
            let logits = self
                .model
                .head_at(&hidden, seq - 1)
                .map_err(|e| e.to_string())?;
            let yes_l = logits
                .narrow(1, self.yes_id, 1)
                .and_then(|t| t.contiguous())
                .and_then(|t| t.to_dtype(DType::F32))
                .and_then(|t| t.flatten_all())
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(|e| e.to_string())?[0];
            let no_l = logits
                .narrow(1, self.no_id, 1)
                .and_then(|t| t.contiguous())
                .and_then(|t| t.to_dtype(DType::F32))
                .and_then(|t| t.flatten_all())
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(|e| e.to_string())?[0];
            let prob = 1.0 / (1.0 + (no_l - yes_l).exp());
            scores.push(prob);
        }
        Ok(scores)
    }

    pub fn rerank(&self, query: &str, docs: &[&str], top_k: usize) -> Result<Vec<(usize, f32)>, String> {
        let pairs: Vec<(&str, &str)> = docs.iter().map(|d| (query, *d)).collect();
        let scores = self.score_pairs(&pairs)?;
        let mut ranked: Vec<(usize, f32)> = scores.into_iter().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        if top_k > 0 && ranked.len() > top_k {
            ranked.truncate(top_k);
        }
        Ok(ranked)
    }
}
