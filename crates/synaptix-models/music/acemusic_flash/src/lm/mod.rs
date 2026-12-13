pub mod loop_state;
pub mod sampler;

use std::collections::BTreeMap;

use synaptix_core::{device::Device, dtype::DType, tensor::Tensor};
use synaptix_tokenizer::{hf::HfTokenizer, Tokenizer};

use crate::{
    config::{
        LoopConfig, Qwen35TowerConfig, SamplingStage, StageSampling, MAX_DURATION_SECONDS,
        MUSIC_TOKEN_VOCAB,
    },
    lm::{
        loop_state::LoopBoundary,
        sampler::{sample_candidates, StageRng},
    },
    loader::Comp,
    prompt::{
        build_chat_prompt, code_generation_budget, completed_abc_prefix, extract_cot,
        given_plan_prefix, parse_cot_metadata, prepare_user_prompt, replace_cot_duration,
        resolve_auto_duration, DitCondition, PlanMetadata,
    },
    qwen35::{
        layer::{LayerCache, Qwen35Layer},
        norm::Qwen35RmsNorm,
        RopeTable,
    },
    FlashError, R,
};

pub struct LmStageOutput {
    pub plan: String,
    pub metadata: PlanMetadata,
    pub condition: DitCondition,
    pub abc: Option<String>,
    pub music_tokens: Vec<u32>,
}

pub struct LmRequest {
    pub caption: String,
    pub lyrics: String,
    pub duration: Option<f64>,
    pub max_duration: Option<f64>,
    pub bpm: Option<f64>,
    pub keyscale: Option<String>,
    pub timesignature: Option<String>,
    pub use_abc: bool,
    pub seed: u64,
    pub sampling: StageSampling,
}

pub struct LoopedLm {
    embed_tokens: Tensor,
    text_head: Tensor,
    music_head: Tensor,
    text_valid: Tensor,
    music_valid: Tensor,
    layers: Vec<Qwen35Layer>,
    norm: Qwen35RmsNorm,
    loop_boundary: LoopBoundary,
    rope: RopeTable,
    prelude_len: usize,
    core_len: usize,
    depth: usize,
    music_first: u32,
    eos_id: u32,
    think_end_id: u32,
    abc_end_id: Option<u32>,
    tokenizer: HfTokenizer,
    device: Device,
    dtype: DType,
}

impl LoopedLm {
    pub fn load(
        lm_comp: &Comp,
        loop_comp: &Comp,
        lm_cfg: &Qwen35TowerConfig,
        loop_cfg: &LoopConfig,
        tokenizer_bytes: &[u8],
        depth_override: Option<usize>,
        dtype: DType,
    ) -> R<Self> {
        let device = lm_comp.device();
        let tokenizer = HfTokenizer::from_bytes(tokenizer_bytes)
            .map_err(|e| FlashError::Load(format!("lm tokenizer: {e}")))?;

        let music_first = tokenizer
            .token_to_id("<|00000|>")
            .ok_or_else(|| FlashError::Load("missing <|00000|> token".into()))?;
        let music_last = tokenizer
            .token_to_id("<|32767|>")
            .ok_or_else(|| FlashError::Load("missing <|32767|> token".into()))?;
        if (music_last - music_first + 1) as usize != MUSIC_TOKEN_VOCAB {
            return Err(FlashError::Load(format!(
                "music token range not 32768: {music_first}..={music_last}"
            )));
        }
        let eos_id = lm_cfg
            .eos_token_id
            .or_else(|| tokenizer.token_to_id("<|im_end|>"))
            .unwrap_or(248044);
        let think_end_id = tokenizer
            .token_to_id("</think>")
            .ok_or_else(|| FlashError::Load("missing </think> token".into()))?;
        let abc_end_id = tokenizer.token_to_id("</abc>");

        let embed_tokens = lm_comp.get("model.language_model.embed_tokens.weight", dtype)?;
        let text_head = embed_tokens
            .narrow(0, 0, music_first as usize)?
            .contiguous()?;
        let music_rows = embed_tokens
            .narrow(0, music_first as usize, MUSIC_TOKEN_VOCAB)?
            .contiguous()?;
        let eos_row = embed_tokens.narrow(0, eos_id as usize, 1)?.contiguous()?;
        let music_head = Tensor::cat(&[&music_rows, &eos_row], 0)?;
        let text_valid = Tensor::from_vec(vec![music_first], vec![1], device)?;
        let music_valid = Tensor::from_vec(vec![(MUSIC_TOKEN_VOCAB + 1) as u32], vec![1], device)?;

        let mut layers = Vec::with_capacity(lm_cfg.num_hidden_layers);
        for i in 0..lm_cfg.num_hidden_layers {
            layers.push(Qwen35Layer::load(
                lm_comp,
                &format!("model.language_model.layers.{i}"),
                i,
                lm_cfg,
                false,
                dtype,
            )?);
        }
        let norm = Qwen35RmsNorm::load(
            lm_comp,
            "model.language_model.norm.weight",
            lm_cfg.rms_norm_eps,
            dtype,
        )?;
        let depth = depth_override.unwrap_or(loop_cfg.depth).clamp(1, 3);
        let loop_boundary = LoopBoundary::load(
            loop_comp,
            loop_cfg,
            lm_cfg.hidden_size,
            24576,
            dtype,
        )?;
        let rope = RopeTable::new(
            lm_cfg.rotary_dim(),
            lm_cfg.rope_parameters.rope_theta,
            24576,
            device,
            dtype,
        )?;

        Ok(Self {
            embed_tokens,
            text_head,
            music_head,
            text_valid,
            music_valid,
            layers,
            norm,
            loop_boundary,
            rope,
            prelude_len: loop_cfg.layout[0],
            core_len: loop_cfg.layout[1],
            depth,
            music_first,
            eos_id,
            think_end_id,
            abc_end_id,
            tokenizer,
            device,
            dtype,
        })
    }

    fn encode(&self, text: &str) -> R<Vec<u32>> {
        self.tokenizer
            .encode(text, false)
            .map(|e| e.ids)
            .map_err(|e| FlashError::Input(format!("encode: {e}")))
    }

    fn decode(&self, ids: &[u32]) -> R<String> {
        self.tokenizer
            .decode(ids, false)
            .map_err(|e| FlashError::Input(format!("decode: {e}")))
    }

    fn new_caches(&self, max_len: usize) -> R<Vec<LayerCache>> {
        let logical = self.logical_layout();
        let mut caches = Vec::with_capacity(logical.len());
        for &phys in &logical {
            caches.push(self.layers[phys].new_cache(max_len, self.dtype, self.device)?);
        }
        Ok(caches)
    }

    fn logical_layout(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(
            self.prelude_len + self.core_len * self.depth + (self.layers.len() - self.prelude_len - self.core_len),
        );
        for i in 0..self.prelude_len {
            out.push(i);
        }
        for _ in 0..self.depth {
            for i in self.prelude_len..self.prelude_len + self.core_len {
                out.push(i);
            }
        }
        for i in self.prelude_len + self.core_len..self.layers.len() {
            out.push(i);
        }
        out
    }

    pub fn forward_tokens(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        caches: &mut [LayerCache],
    ) -> R<Tensor> {
        let len = tokens.len();
        self.rope.ensure_len(start_pos + len)?;
        self.loop_boundary.ensure_len(start_pos + len)?;
        let ids_i64: Vec<i64> = tokens.iter().map(|&t| t as i64).collect();
        let idx = Tensor::from_vec(ids_i64, vec![len], self.device)?;
        let mut hidden = self.embed_tokens.index_select(0, &idx)?.unsqueeze(0)?;

        let mut logical_idx = 0usize;
        for phys in 0..self.prelude_len {
            hidden = self.layers[phys].forward_cached(&hidden, &self.rope, &mut caches[logical_idx])?;
            logical_idx += 1;
        }
        let write = self.loop_boundary.compute_write(&hidden)?;
        for visit in 0..self.depth {
            hidden = if visit == 0 {
                self.loop_boundary.inject_first(&write, start_pos, len)?
            } else {
                self.loop_boundary.inject_next(&hidden, &write)?
            };
            for phys in self.prelude_len..self.prelude_len + self.core_len {
                hidden = self.layers[phys].forward_cached(&hidden, &self.rope, &mut caches[logical_idx])?;
                logical_idx += 1;
            }
        }
        for phys in self.prelude_len + self.core_len..self.layers.len() {
            hidden = self.layers[phys].forward_cached(&hidden, &self.rope, &mut caches[logical_idx])?;
            logical_idx += 1;
        }
        let last = hidden.narrow(1, len - 1, 1)?.contiguous()?;
        self.norm.forward(&last)
    }

    fn sample_from_head(
        &self,
        last_hidden: &Tensor,
        head: &Tensor,
        valid: &Tensor,
        recent: &[usize],
        cfg: SamplingStage,
        rng: &mut StageRng,
    ) -> R<usize> {
        let h2 = last_hidden.reshape(vec![1, last_hidden.dims()[2]])?;
        let logits_f32 = h2.linear(head)?.to_dtype(DType::F32)?;
        let cand_k = (cfg.top_k.max(256)).min(logits_f32.dims()[1]);
        if let Ok(top_idx) = logits_f32.topk_wide(valid, cand_k) {
            let idx_1d = top_idx.squeeze(0)?;
            let top_val = logits_f32.squeeze(0)?.index_select(0, &idx_1d)?;
            let idx_v: Vec<u32> = idx_1d.to_vec1()?;
            let val_v: Vec<f32> = top_val.to_vec1()?;
            return Ok(sample_candidates(&idx_v, &val_v, recent, cfg, rng));
        }
        let all: Vec<f32> = logits_f32.flatten_all()?.to_vec1()?;
        let idx_v: Vec<u32> = (0..all.len() as u32).collect();
        Ok(sample_candidates(&idx_v, &all, recent, cfg, rng))
    }

    fn sample_text_stage(
        &mut self,
        prefix_ids: &[u32],
        limit: usize,
        stop_id: Option<u32>,
        stop_str: &str,
        cfg: SamplingStage,
        seed: u64,
        on_step: &mut dyn FnMut(usize, usize) -> bool,
    ) -> R<Vec<u32>> {
        let mut caches = self.new_caches((prefix_ids.len() + limit).max(2048))?;
        let mut pos = 0usize;
        let mut last_h = self.forward_tokens(prefix_ids, pos, &mut caches)?;
        pos += prefix_ids.len();

        let mut rng = StageRng::new(seed);
        let mut out_ids: Vec<u32> = Vec::new();
        let mut recent: Vec<usize> = Vec::new();
        for step in 0..limit {
            if !on_step(step, limit) {
                return Err(FlashError::Cancelled);
            }
            let next_id = self.sample_from_head(
                &last_h,
                &self.text_head,
                &self.text_valid,
                &recent,
                cfg,
                &mut rng,
            )? as u32;
            out_ids.push(next_id);
            recent.push(next_id as usize);
            if next_id == self.eos_id || stop_id == Some(next_id) {
                break;
            }
            if stop_id.is_none() && !stop_str.is_empty() && out_ids.len() >= 2 {
                let tail_start = out_ids.len().saturating_sub(8);
                if let Ok(tail) = self.decode(&out_ids[tail_start..]) {
                    if tail.contains(stop_str) {
                        break;
                    }
                }
            }
            last_h = self.forward_tokens(&[next_id], pos, &mut caches)?;
            pos += 1;
        }
        Ok(out_ids)
    }

    fn sample_music_stage(
        &mut self,
        prefix_ids: &[u32],
        limit: usize,
        cfg: SamplingStage,
        seed: u64,
        on_step: &mut dyn FnMut(usize, usize) -> bool,
    ) -> R<Vec<u32>> {
        let mut caches = self.new_caches((prefix_ids.len() + limit).max(4096))?;
        let mut pos = 0usize;
        let mut last_h = self.forward_tokens(prefix_ids, pos, &mut caches)?;
        pos += prefix_ids.len();

        let mut rng = StageRng::new(seed);
        let mut music_tokens: Vec<u32> = Vec::with_capacity(limit.min(8192));
        let mut recent: Vec<usize> = Vec::new();
        for step in 0..limit {
            if !on_step(step, limit) {
                return Err(FlashError::Cancelled);
            }
            let idx = self.sample_from_head(
                &last_h,
                &self.music_head,
                &self.music_valid,
                &recent,
                cfg,
                &mut rng,
            )?;
            if idx == MUSIC_TOKEN_VOCAB {
                break;
            }
            let token_id = self.music_first + idx as u32;
            music_tokens.push(idx as u32);
            recent.push(idx);
            last_h = self.forward_tokens(&[token_id], pos, &mut caches)?;
            pos += 1;
        }
        Ok(music_tokens)
    }

    pub fn generate(
        &mut self,
        req: &LmRequest,
        on_progress: &mut dyn FnMut(&str, usize, usize) -> bool,
    ) -> R<LmStageOutput> {
        let user = prepare_user_prompt(&req.caption, &req.lyrics)?;
        let chat = build_chat_prompt(&user, req.use_abc);
        let max_dur = req.max_duration.unwrap_or(MAX_DURATION_SECONDS).min(MAX_DURATION_SECONDS);
        let music_limit = code_generation_budget(req.duration.unwrap_or(max_dur))?;

        let mut given: BTreeMap<String, String> = BTreeMap::new();
        if let Some(bpm) = req.bpm {
            let s = if (bpm - bpm.round()).abs() < 1e-6 {
                format!("{}", bpm.round() as i64)
            } else {
                format!("{bpm:.1}")
            };
            given.insert("bpm".into(), s);
        }
        if let Some(ref ks) = req.keyscale {
            if !ks.trim().is_empty() {
                given.insert("keyscale".into(), ks.trim().to_string());
            }
        }
        if let Some(ref ts) = req.timesignature {
            if !ts.trim().is_empty() {
                given.insert("timesignature".into(), ts.trim().to_string());
            }
        }
        if let Some(dur) = req.duration {
            let d = dur.min(max_dur);
            let s = if (d - d.round()).abs() < 1e-6 {
                format!("{}", d.round() as i64)
            } else {
                format!("{d:.2}")
            };
            given.insert("duration".into(), s);
        }

        let mut plan_seed_ids = if let Some(bpm_v) = given.get("bpm") {
            self.encode(&format!("<think>\nbpm: {bpm_v}\n"))?
        } else {
            Vec::new()
        };

        let mut plan_text: String;
        let mut meta: PlanMetadata;
        let mut attempt = 0usize;
        loop {
            let mut prefix = self.encode(&chat)?;
            prefix.extend_from_slice(&plan_seed_ids);
            let seed = req.seed.wrapping_add((attempt as u64).wrapping_mul(1_000_003));
            let gen = self.sample_text_stage(
                &prefix,
                1024,
                Some(self.think_end_id),
                "</think>",
                req.sampling.plan,
                seed,
                &mut |s, n| on_progress("plan", s, n),
            )?;
            let mut combined = plan_seed_ids.clone();
            combined.extend_from_slice(&gen);
            let decoded = self.decode(&combined)?;
            let (cot, complete) = extract_cot(&decoded);
            if complete {
                if let Some(forced) = given_plan_prefix(&cot, &given) {
                    plan_seed_ids = self.encode(&forced)?;
                    continue;
                }
                if let Ok(parsed) = parse_cot_metadata(&cot) {
                    plan_text = cot;
                    meta = parsed;
                    break;
                }
            }
            attempt += 1;
            if attempt >= 5 {
                return Err(FlashError::Input("LM failed to produce valid plan".into()));
            }
            plan_seed_ids = if let Some(bpm_v) = given.get("bpm") {
                self.encode(&format!("<think>\nbpm: {bpm_v}\n"))?
            } else {
                Vec::new()
            };
        }

        let duration = if given.contains_key("duration") {
            meta.duration.unwrap_or(req.duration.unwrap_or(30.0)).min(max_dur)
        } else {
            resolve_auto_duration(&meta, max_dur)
        };
        if meta.duration != Some(duration) {
            plan_text = replace_cot_duration(&plan_text, duration);
            if let Ok(parsed) = parse_cot_metadata(&plan_text) {
                meta = parsed;
            }
        }

        let condition = DitCondition {
            caption: meta.caption.clone().unwrap_or_else(|| req.caption.clone()),
            lyrics: req.lyrics.clone(),
            duration_seconds: duration,
            bpm: meta.bpm.clone(),
            timesignature: meta.timesignature.clone(),
            keyscale: meta.keyscale.clone(),
            vocal_language: meta.language.clone(),
        };

        let (abc_opt, music_prefix_text) = if req.use_abc {
            let abc_prefix_str = format!("{chat}{plan_text}\n<abc>\n");
            let abc_prefix_ids = self.encode(&abc_prefix_str)?;
            let abc_ids = self.sample_text_stage(
                &abc_prefix_ids,
                8192,
                self.abc_end_id,
                "</abc>",
                req.sampling.abc,
                req.seed,
                &mut |s, n| on_progress("abc", s, n),
            )?;
            let mut score = self.decode(&abc_ids)?;
            if let Some(end_pos) = score.find("</abc>") {
                score.truncate(end_pos + "</abc>".len());
            }
            if score.ends_with("</abc>") {
                let clean = score.strip_suffix("</abc>").unwrap_or(&score).to_string();
                (Some(clean), format!("{chat}{plan_text}\n<abc>\n{score}\n\n"))
            } else {
                let complete = completed_abc_prefix(&score);
                if complete.is_empty() {
                    let chat_no_abc = build_chat_prompt(&user, false);
                    (None, format!("{chat_no_abc}{plan_text}\n\n"))
                } else {
                    let closed = format!("{complete}\n</abc>");
                    (Some(complete), format!("{chat}{plan_text}\n<abc>\n{closed}\n\n"))
                }
            }
        } else {
            (None, format!("{chat}{plan_text}\n\n"))
        };

        let music_prefix_ids = self.encode(&music_prefix_text)?;
        let music_tokens = self.sample_music_stage(
            &music_prefix_ids,
            music_limit,
            req.sampling.music,
            req.seed.wrapping_add(1),
            &mut |s, n| on_progress("music", s, n),
        )?;
        if music_tokens.is_empty() {
            return Err(FlashError::Input("LM emitted no music tokens".into()));
        }

        Ok(LmStageOutput {
            plan: plan_text,
            metadata: meta,
            condition,
            abc: abc_opt,
            music_tokens,
        })
    }
}
