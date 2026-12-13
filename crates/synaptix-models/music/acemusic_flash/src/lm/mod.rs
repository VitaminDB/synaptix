pub mod drafter;
pub mod graph;
pub mod loop_state;
pub mod sampler;

use std::collections::BTreeMap;

use synaptix_core::{device::Device, dtype::DType, tensor::Tensor};
use synaptix_tokenizer::{hf::HfTokenizer, Tokenizer};

use crate::{
    config::{
        DrafterConfig, LoopConfig, Qwen35TowerConfig, SamplingStage, StageSampling,
        MAX_DURATION_SECONDS, MUSIC_TOKEN_VOCAB,
    },
    lm::{
        drafter::DSparkDrafter,
        graph::{TextDecodeGraph, VerifyGraph},
        loop_state::LoopBoundary,
        sampler::{
            prob_of, sample_candidates, sample_from_dist, sample_residual, truncated_distribution,
            StageRng,
        },
    },
    loader::Comp,
    prompt::{
        build_chat_prompt, code_generation_budget, completed_abc_prefix, extract_cot,
        given_plan_prefix, parse_cot_metadata, prepare_user_prompt, replace_cot_duration,
        resolve_auto_duration, DitCondition, PlanMetadata,
    },
    qwen35::{
        gdn::GdnState,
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

const GRAPH_CACHE_CAP: usize = 16384;

struct LmRuntime {
    caches: Vec<LayerCache>,
    step_snaps: Vec<Option<Vec<GdnState>>>,
    full_valid_rows: Option<Tensor>,
    text_graph: Option<TextDecodeGraph>,
    verify_graph: Option<VerifyGraph>,
    cap: usize,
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
    drafter: Option<DSparkDrafter>,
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
    runtime: Option<LmRuntime>,
}

impl LoopedLm {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        lm_comp: &Comp,
        loop_comp: &Comp,
        drafter_opt: Option<(&Comp, &DrafterConfig)>,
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
        let drafter = match drafter_opt {
            Some((d_comp, d_cfg)) => Some(DSparkDrafter::load(
                d_comp,
                d_cfg,
                depth,
                music_first,
                eos_id,
                dtype,
            )?),
            None => None,
        };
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
            drafter,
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
            runtime: None,
        })
    }

    fn take_runtime(&mut self, needed: usize, block_size: usize) -> R<LmRuntime> {
        let cap = needed.max(GRAPH_CACHE_CAP);
        self.rope.ensure_len(cap)?;
        self.loop_boundary.ensure_len(cap)?;
        let mut rt = match self.runtime.take() {
            Some(r) if r.cap >= cap => r,
            _ => {
                let caches = self.new_caches(cap)?;
                let mut step_snaps: Vec<Option<Vec<GdnState>>> = Vec::with_capacity(caches.len());
                for c in &caches {
                    match c {
                        LayerCache::Linear(g) => {
                            let mut v = Vec::with_capacity(block_size.max(1));
                            for _ in 0..block_size.max(1) {
                                v.push(g.snapshot()?);
                            }
                            step_snaps.push(Some(v));
                        }
                        LayerCache::Full(_) => step_snaps.push(None),
                    }
                }
                LmRuntime {
                    caches,
                    step_snaps,
                    full_valid_rows: None,
                    text_graph: None,
                    verify_graph: None,
                    cap,
                }
            }
        };
        for c in &mut rt.caches {
            match c {
                LayerCache::Full(kv) => kv.set_len(0),
                LayerCache::Linear(g) => g.clear()?,
            }
        }
        Ok(rt)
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
            self.prelude_len
                + self.core_len * self.depth
                + (self.layers.len() - self.prelude_len - self.core_len),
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

    fn forward_tokens_inner(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        caches: &mut [LayerCache],
        tap_layers: Option<&[usize]>,
        all_rows: bool,
    ) -> R<(Tensor, Option<Tensor>)> {
        let len = tokens.len();
        self.rope.ensure_len(start_pos + len)?;
        self.loop_boundary.ensure_len(start_pos + len)?;
        let ids_i64: Vec<i64> = tokens.iter().map(|&t| t as i64).collect();
        let idx = Tensor::from_vec(ids_i64, vec![len], self.device)?;
        let mut hidden = self.embed_tokens.index_select(0, &idx)?.unsqueeze(0)?;

        let mut captured: Vec<Option<Tensor>> = tap_layers
            .map(|t| vec![None; t.len()])
            .unwrap_or_default();
        let mut maybe_capture = |lidx: usize, h: &Tensor| {
            if let Some(taps) = tap_layers {
                for (slot, &want) in taps.iter().enumerate() {
                    if want == lidx {
                        captured[slot] = Some(h.clone());
                    }
                }
            }
        };

        let mut logical_idx = 0usize;
        for phys in 0..self.prelude_len {
            hidden =
                self.layers[phys].forward_cached(&hidden, &self.rope, &mut caches[logical_idx])?;
            maybe_capture(logical_idx, &hidden);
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
                hidden = self.layers[phys]
                    .forward_cached(&hidden, &self.rope, &mut caches[logical_idx])?;
                maybe_capture(logical_idx, &hidden);
                logical_idx += 1;
            }
        }
        for phys in self.prelude_len + self.core_len..self.layers.len() {
            hidden =
                self.layers[phys].forward_cached(&hidden, &self.rope, &mut caches[logical_idx])?;
            maybe_capture(logical_idx, &hidden);
            logical_idx += 1;
        }

        let tap_cat = if tap_layers.is_some() {
            let mut parts: Vec<Tensor> = Vec::with_capacity(captured.len());
            for c in captured {
                parts.push(c.ok_or_else(|| FlashError::Input("missing tap layer".into()))?);
            }
            let refs: Vec<&Tensor> = parts.iter().collect();
            Some(Tensor::cat(&refs, 2)?)
        } else {
            None
        };

        let normed = if all_rows {
            self.norm.forward(&hidden)?
        } else {
            let last = hidden.narrow(1, len - 1, 1)?.contiguous()?;
            self.norm.forward(&last)?
        };
        Ok((normed, tap_cat))
    }

    fn forward_verify_with_taps(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        caches: &mut [LayerCache],
        step_snaps: &mut [Option<Vec<GdnState>>],
        tap_layers: &[usize],
    ) -> R<(Tensor, Tensor)> {
        let len = tokens.len();
        self.rope.ensure_len(start_pos + len)?;
        self.loop_boundary.ensure_len(start_pos + len)?;
        let ids_i64: Vec<i64> = tokens.iter().map(|&t| t as i64).collect();
        let idx = Tensor::from_vec(ids_i64, vec![len], self.device)?;
        let mut hidden = self.embed_tokens.index_select(0, &idx)?.unsqueeze(0)?;

        let mut captured: Vec<Option<Tensor>> = vec![None; tap_layers.len()];
        let mut maybe_capture = |lidx: usize, h: &Tensor| {
            for (slot, &want) in tap_layers.iter().enumerate() {
                if want == lidx {
                    captured[slot] = Some(h.clone());
                }
            }
        };

        let mut logical_idx = 0usize;
        for phys in 0..self.prelude_len {
            hidden = self.layers[phys].forward_verify(
                &hidden,
                &self.rope,
                &mut caches[logical_idx],
                step_snaps[logical_idx].as_deref_mut(),
            )?;
            maybe_capture(logical_idx, &hidden);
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
                hidden = self.layers[phys].forward_verify(
                    &hidden,
                    &self.rope,
                    &mut caches[logical_idx],
                    step_snaps[logical_idx].as_deref_mut(),
                )?;
                maybe_capture(logical_idx, &hidden);
                logical_idx += 1;
            }
        }
        for phys in self.prelude_len + self.core_len..self.layers.len() {
            hidden = self.layers[phys].forward_verify(
                &hidden,
                &self.rope,
                &mut caches[logical_idx],
                step_snaps[logical_idx].as_deref_mut(),
            )?;
            maybe_capture(logical_idx, &hidden);
            logical_idx += 1;
        }

        let mut parts: Vec<Tensor> = Vec::with_capacity(captured.len());
        for c in captured {
            parts.push(c.ok_or_else(|| FlashError::Input("missing tap layer".into()))?);
        }
        let refs: Vec<&Tensor> = parts.iter().collect();
        let tap_cat = Tensor::cat(&refs, 2)?;
        let normed = self.norm.forward(&hidden)?;
        Ok((normed, tap_cat))
    }

    fn forward_decode_step_dev(
        &self,
        tok_dev: &Tensor,
        pos_dev: &Tensor,
        tcache_dev: &Tensor,
        caches: &mut [LayerCache],
        out_top_idx: &mut Tensor,
        out_top_val: &mut Tensor,
        cand_k: usize,
    ) -> R<()> {
        let mut hidden = self.embed_tokens.embed_gather(tok_dev)?.unsqueeze(0)?;
        let mut logical_idx = 0usize;
        for phys in 0..self.prelude_len {
            hidden = self.layers[phys].forward_decode_dev(
                &hidden,
                &self.rope,
                &mut caches[logical_idx],
                pos_dev,
                tcache_dev,
            )?;
            logical_idx += 1;
        }
        let write = self.loop_boundary.compute_write(&hidden)?;
        for visit in 0..self.depth {
            hidden = if visit == 0 {
                self.loop_boundary.inject_first_dev(&write, pos_dev)?
            } else {
                self.loop_boundary.inject_next(&hidden, &write)?
            };
            for phys in self.prelude_len..self.prelude_len + self.core_len {
                hidden = self.layers[phys].forward_decode_dev(
                    &hidden,
                    &self.rope,
                    &mut caches[logical_idx],
                    pos_dev,
                    tcache_dev,
                )?;
                logical_idx += 1;
            }
        }
        for phys in self.prelude_len + self.core_len..self.layers.len() {
            hidden = self.layers[phys].forward_decode_dev(
                &hidden,
                &self.rope,
                &mut caches[logical_idx],
                pos_dev,
                tcache_dev,
            )?;
            logical_idx += 1;
        }
        let normed = self.norm.forward(&hidden)?;
        let h2 = normed.reshape(vec![1, normed.dims()[2]])?;
        let logits_f32 = h2.linear(&self.text_head)?.to_dtype(DType::F32)?;
        let top_idx = logits_f32.topk_wide(&self.text_valid, cand_k)?.squeeze(0)?;
        let vocab = logits_f32.dims()[1];
        let top_val = logits_f32
            .reshape(vec![vocab, 1])?
            .embed_gather(&top_idx)?
            .squeeze(1)?;
        out_top_idx.copy_from(&top_idx)?;
        out_top_val.copy_from(&top_val)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_verify_step_dev(
        &self,
        toks_dev: &Tensor,
        pos_dev: &Tensor,
        loop_pos_dev: &Tensor,
        tcache_dev: &Tensor,
        caches: &mut [LayerCache],
        step_snaps: &mut [Option<Vec<GdnState>>],
        tap_layers: &[usize],
        valid_rows: &Tensor,
        cand_k: usize,
        out_top_idx: &mut Tensor,
        out_top_val: &mut Tensor,
        out_taps: &mut Tensor,
    ) -> R<()> {
        let mut hidden = self.embed_tokens.embed_gather(toks_dev)?.unsqueeze(0)?;
        let mut captured: Vec<Option<Tensor>> = vec![None; tap_layers.len()];
        let mut maybe_capture = |lidx: usize, h: &Tensor| {
            for (slot, &want) in tap_layers.iter().enumerate() {
                if want == lidx {
                    captured[slot] = Some(h.clone());
                }
            }
        };
        let mut logical_idx = 0usize;
        for phys in 0..self.prelude_len {
            hidden = self.layers[phys].forward_verify_dev(
                &hidden,
                &self.rope,
                &mut caches[logical_idx],
                step_snaps[logical_idx].as_deref_mut(),
                pos_dev,
                tcache_dev,
            )?;
            maybe_capture(logical_idx, &hidden);
            logical_idx += 1;
        }
        let write = self.loop_boundary.compute_write(&hidden)?;
        for visit in 0..self.depth {
            hidden = if visit == 0 {
                self.loop_boundary.inject_first_dev(&write, loop_pos_dev)?
            } else {
                self.loop_boundary.inject_next(&hidden, &write)?
            };
            for phys in self.prelude_len..self.prelude_len + self.core_len {
                hidden = self.layers[phys].forward_verify_dev(
                    &hidden,
                    &self.rope,
                    &mut caches[logical_idx],
                    step_snaps[logical_idx].as_deref_mut(),
                    pos_dev,
                    tcache_dev,
                )?;
                maybe_capture(logical_idx, &hidden);
                logical_idx += 1;
            }
        }
        for phys in self.prelude_len + self.core_len..self.layers.len() {
            hidden = self.layers[phys].forward_verify_dev(
                &hidden,
                &self.rope,
                &mut caches[logical_idx],
                step_snaps[logical_idx].as_deref_mut(),
                pos_dev,
                tcache_dev,
            )?;
            maybe_capture(logical_idx, &hidden);
            logical_idx += 1;
        }
        let mut parts: Vec<Tensor> = Vec::with_capacity(captured.len());
        for c in captured {
            parts.push(c.ok_or_else(|| FlashError::Input("missing tap layer".into()))?);
        }
        let refs: Vec<&Tensor> = parts.iter().collect();
        let tap_cat = Tensor::cat(&refs, 2)?;
        let normed = self.norm.forward(&hidden)?;
        let h2 = normed.squeeze(0)?.contiguous()?;
        let logits_f32 = h2.linear(&self.music_head)?.to_dtype(DType::F32)?;
        let top_idx = logits_f32.topk_wide(valid_rows, cand_k)?;
        let n_rows = logits_f32.dims()[0];
        let vocab = logits_f32.dims()[1];
        let mut val_rows: Vec<Tensor> = Vec::with_capacity(n_rows);
        for r in 0..n_rows {
            let idx_r = top_idx.narrow(0, r, 1)?.squeeze(0)?.contiguous()?;
            let row_col = logits_f32.narrow(0, r, 1)?.contiguous()?.reshape(vec![vocab, 1])?;
            val_rows.push(row_col.embed_gather(&idx_r)?.reshape(vec![1, cand_k])?);
        }
        let val_refs: Vec<&Tensor> = val_rows.iter().collect();
        let top_val = Tensor::cat(&val_refs, 0)?;
        out_top_idx.copy_from(&top_idx)?;
        out_top_val.copy_from(&top_val)?;
        out_taps.copy_from(&tap_cat)?;
        Ok(())
    }

    pub fn forward_tokens(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        caches: &mut [LayerCache],
    ) -> R<Tensor> {
        let (normed, _) = self.forward_tokens_inner(tokens, start_pos, caches, None, false)?;
        Ok(normed)
    }

    fn dist_from_logits_1d(
        logits_row: &Tensor,
        valid: &Tensor,
        recent: &[usize],
        cfg: SamplingStage,
    ) -> R<Vec<(usize, f32)>> {
        let vocab = logits_row.numel();
        let logits_2d = logits_row.reshape(vec![1, vocab])?.to_dtype(DType::F32)?;
        let cand_k = (cfg.top_k.max(256)).min(vocab);
        let top_idx = logits_2d.topk_wide(valid, cand_k)?;
        let idx_1d = top_idx.squeeze(0)?;
        let top_val = logits_2d.reshape(vec![vocab, 1])?.embed_gather(&idx_1d)?.squeeze(1)?;
        let idx_v: Vec<u32> = idx_1d.to_vec1()?;
        let val_v: Vec<f32> = top_val.to_vec1()?;
        Ok(truncated_distribution(&idx_v, &val_v, recent, cfg))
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
        let vocab = logits_f32.dims()[1];
        let cand_k = (cfg.top_k.max(256)).min(vocab);
        let top_idx = logits_f32.topk_wide(valid, cand_k)?;
        let idx_1d = top_idx.squeeze(0)?;
        let top_val = logits_f32.reshape(vec![vocab, 1])?.embed_gather(&idx_1d)?.squeeze(1)?;
        let idx_v: Vec<u32> = idx_1d.to_vec1()?;
        let val_v: Vec<f32> = top_val.to_vec1()?;
        Ok(sample_candidates(&idx_v, &val_v, recent, cfg, rng))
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
        let block_size = self.drafter.as_ref().map(|d| d.block_size()).unwrap_or(4);
        let mut rt = self.take_runtime(prefix_ids.len() + limit + 4, block_size)?;
        let res = self.sample_text_stage_with_rt(
            &mut rt,
            prefix_ids,
            limit,
            stop_id,
            stop_str,
            cfg,
            seed,
            on_step,
        );
        self.runtime = Some(rt);
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn sample_text_stage_with_rt(
        &mut self,
        rt: &mut LmRuntime,
        prefix_ids: &[u32],
        limit: usize,
        stop_id: Option<u32>,
        stop_str: &str,
        cfg: SamplingStage,
        seed: u64,
        on_step: &mut dyn FnMut(usize, usize) -> bool,
    ) -> R<Vec<u32>> {
        let mut pos = 0usize;
        let last_h = self.forward_tokens(prefix_ids, pos, &mut rt.caches)?;
        pos += prefix_ids.len();

        let text_vocab = self.text_head.dims()[0];
        let cand_k = (cfg.top_k.max(256)).min(text_vocab);
        if self.device.is_cuda()
            && rt.text_graph.as_ref().map(|g| g.cand_k) != Some(cand_k)
        {
            let model_ref = &*self;
            rt.text_graph = Some(TextDecodeGraph::capture(
                self.device,
                cand_k,
                pos,
                &mut rt.caches,
                |tok_d, pos_d, tc_d, c, out_i, out_v| {
                    model_ref.forward_decode_step_dev(tok_d, pos_d, tc_d, c, out_i, out_v, cand_k)
                },
            )?);
        }

        let mut rng = StageRng::new(seed);
        let mut out_ids: Vec<u32> = Vec::new();
        let mut recent: Vec<usize> = Vec::new();
        let mut cur_hidden = Some(last_h);
        for step in 0..limit {
            if !on_step(step, limit) {
                return Err(FlashError::Cancelled);
            }
            let next_id = if let Some(h) = cur_hidden.take() {
                self.sample_from_head(
                    &h,
                    &self.text_head,
                    &self.text_valid,
                    &recent,
                    cfg,
                    &mut rng,
                )? as u32
            } else {
                let g = rt.text_graph.as_ref().unwrap();
                let idx_v: Vec<u32> = g.out_top_idx.to_vec1()?;
                let val_v: Vec<f32> = g.out_top_val.to_vec1()?;
                sample_candidates(&idx_v, &val_v, &recent, cfg, &mut rng) as u32
            };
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
            if let Some(ref mut g) = rt.text_graph {
                g.run(next_id, pos)?;
                pos += 1;
            } else {
                cur_hidden = Some(self.forward_tokens(&[next_id], pos, &mut rt.caches)?);
                pos += 1;
            }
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
        if self.drafter.is_some() {
            return self.sample_music_stage_speculative(prefix_ids, limit, cfg, seed, on_step);
        }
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

    fn sample_music_stage_speculative(
        &mut self,
        prefix_ids: &[u32],
        limit: usize,
        cfg: SamplingStage,
        seed: u64,
        on_step: &mut dyn FnMut(usize, usize) -> bool,
    ) -> R<Vec<u32>> {
        let mut drafter = self.drafter.take().unwrap();
        let res = self.run_speculative_loop(&mut drafter, prefix_ids, limit, cfg, seed, on_step);
        self.drafter = Some(drafter);
        res
    }

    fn run_speculative_loop(
        &mut self,
        drafter: &mut DSparkDrafter,
        prefix_ids: &[u32],
        limit: usize,
        cfg: SamplingStage,
        seed: u64,
        on_step: &mut dyn FnMut(usize, usize) -> bool,
    ) -> R<Vec<u32>> {
        let block_size = drafter.block_size();
        let mut rt = self.take_runtime(prefix_ids.len() + limit + block_size + 4, block_size)?;
        let res = self.run_speculative_loop_with_rt(
            &mut rt,
            drafter,
            prefix_ids,
            limit,
            cfg,
            seed,
            on_step,
        );
        self.runtime = Some(rt);
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn run_speculative_loop_with_rt(
        &mut self,
        rt: &mut LmRuntime,
        drafter: &mut DSparkDrafter,
        prefix_ids: &[u32],
        limit: usize,
        cfg: SamplingStage,
        seed: u64,
        on_step: &mut dyn FnMut(usize, usize) -> bool,
    ) -> R<Vec<u32>> {
        drafter.reset()?;
        let taps_order = drafter.taps().to_vec();
        let block_size = drafter.block_size();
        if rt.full_valid_rows.as_ref().map(|t| t.dims()[0]) != Some(block_size + 1) {
            rt.full_valid_rows = Some(Tensor::from_vec(
                vec![(MUSIC_TOKEN_VOCAB + 1) as u32; block_size + 1],
                vec![block_size + 1],
                self.device,
            )?);
        }
        let full_valid_rows = rt.full_valid_rows.as_ref().unwrap().clone();
        let cand_k = (cfg.top_k.max(256)).min(MUSIC_TOKEN_VOCAB + 1);

        let (prefill_h, prefill_taps) =
            self.forward_tokens_inner(prefix_ids, 0, &mut rt.caches, Some(&taps_order), false)?;
        let mut pos = prefix_ids.len();
        let prefill_taps_t = prefill_taps.unwrap();
        let tap_dim = prefill_taps_t.dims()[2];
        drafter.append_taps(&prefill_taps_t)?;

        if self.device.is_cuda()
            && rt.verify_graph.as_ref().map(|g| (g.n_rows, g.cand_k)) != Some((block_size + 1, cand_k))
        {
            let model_ref = &*self;
            rt.verify_graph = Some(VerifyGraph::capture(
                self.device,
                self.dtype,
                block_size + 1,
                cand_k,
                tap_dim,
                pos,
                &mut rt.caches,
                &mut rt.step_snaps,
                |toks_d, pos_d, lp_d, tc_d, c, snaps, out_i, out_v, out_t| {
                    model_ref.forward_verify_step_dev(
                        toks_d,
                        pos_d,
                        lp_d,
                        tc_d,
                        c,
                        snaps,
                        &taps_order,
                        &full_valid_rows,
                        cand_k,
                        out_i,
                        out_v,
                        out_t,
                    )
                },
            )?);
        }

        let mut rng = StageRng::new(seed);
        let mut music_tokens: Vec<u32> = Vec::with_capacity(limit.min(8192));
        let mut recent: Vec<usize> = Vec::new();

        if !on_step(0, limit) {
            return Err(FlashError::Cancelled);
        }
        let first_idx = self.sample_from_head(
            &prefill_h,
            &self.music_head,
            &self.music_valid,
            &recent,
            cfg,
            &mut rng,
        )?;
        if first_idx == MUSIC_TOKEN_VOCAB {
            return Ok(music_tokens);
        }
        music_tokens.push(first_idx as u32);
        recent.push(first_idx);
        let mut anchor_id = self.music_first + first_idx as u32;

        while music_tokens.len() < limit {
            if !on_step(music_tokens.len(), limit) {
                return Err(FlashError::Cancelled);
            }
            let remaining = limit - music_tokens.len();
            let draft_k = block_size.min(remaining);

            let draft_logits_all = drafter.forward_block_logits(
                anchor_id,
                &self.embed_tokens,
                &self.music_head,
                draft_k,
            )?;

            let mut draft_rows: Vec<usize> = Vec::with_capacity(draft_k);
            let mut draft_ids: Vec<u32> = Vec::with_capacity(draft_k);
            let mut draft_dists: Vec<Vec<(usize, f32)>> = Vec::with_capacity(draft_k);
            let mut sim_recent = recent.clone();
            let mut prev_id = anchor_id;
            for i in 0..draft_k {
                let row_l = draft_logits_all.narrow(0, i, 1)?.contiguous()?;
                let bias = drafter.markov_bias_music(prev_id)?;
                let biased = row_l.add(&bias)?;
                let dist = Self::dist_from_logits_1d(&biased, &self.music_valid, &sim_recent, cfg)?;
                let choice = sample_from_dist(&dist, &mut rng);
                let tok_id = if choice == MUSIC_TOKEN_VOCAB {
                    self.eos_id
                } else {
                    self.music_first + choice as u32
                };
                draft_rows.push(choice);
                draft_ids.push(tok_id);
                draft_dists.push(dist);
                sim_recent.push(choice);
                prev_id = tok_id;
            }

            let mut verify_ids = Vec::with_capacity(1 + draft_k);
            verify_ids.push(anchor_id);
            verify_ids.extend_from_slice(&draft_ids);

            let n_rows = verify_ids.len();
            let (top_idx_all, top_val_all, taps_t) = if n_rows == block_size + 1 {
                if let Some(ref mut vg) = rt.verify_graph {
                    vg.run(&verify_ids, pos)?;
                    (
                        vg.out_top_idx.clone(),
                        vg.out_top_val.clone(),
                        vg.out_taps.clone(),
                    )
                } else {
                    let (verify_h, taps_t) = self.forward_verify_with_taps(
                        &verify_ids,
                        pos,
                        &mut rt.caches,
                        &mut rt.step_snaps,
                        &taps_order,
                    )?;
                    let verify_h2 = verify_h.squeeze(0)?.contiguous()?;
                    let target_logits = verify_h2.linear(&self.music_head)?.to_dtype(DType::F32)?;
                    let top_idx_all = target_logits.topk_wide(&full_valid_rows, cand_k)?;
                    let vocab = target_logits.dims()[1];
                    let mut val_rows: Vec<Tensor> = Vec::with_capacity(n_rows);
                    for r in 0..n_rows {
                        let idx_r = top_idx_all.narrow(0, r, 1)?.squeeze(0)?.contiguous()?;
                        let row_col = target_logits.narrow(0, r, 1)?.contiguous()?.reshape(vec![vocab, 1])?;
                        val_rows.push(row_col.embed_gather(&idx_r)?.reshape(vec![1, cand_k])?);
                    }
                    let val_refs: Vec<&Tensor> = val_rows.iter().collect();
                    (top_idx_all, Tensor::cat(&val_refs, 0)?, taps_t)
                }
            } else {
                let (verify_h, taps_t) = self.forward_verify_with_taps(
                    &verify_ids,
                    pos,
                    &mut rt.caches,
                    &mut rt.step_snaps,
                    &taps_order,
                )?;
                let verify_h2 = verify_h.squeeze(0)?.contiguous()?;
                let target_logits = verify_h2.linear(&self.music_head)?.to_dtype(DType::F32)?;
                let valid_rows = full_valid_rows.narrow(0, 0, n_rows)?.contiguous()?;
                let top_idx_all = target_logits.topk_wide(&valid_rows, cand_k)?;
                let vocab = target_logits.dims()[1];
                let mut val_rows: Vec<Tensor> = Vec::with_capacity(n_rows);
                for r in 0..n_rows {
                    let idx_r = top_idx_all.narrow(0, r, 1)?.squeeze(0)?.contiguous()?;
                    let row_col = target_logits.narrow(0, r, 1)?.contiguous()?.reshape(vec![vocab, 1])?;
                    val_rows.push(row_col.embed_gather(&idx_r)?.reshape(vec![1, cand_k])?);
                }
                let val_refs: Vec<&Tensor> = val_rows.iter().collect();
                (top_idx_all, Tensor::cat(&val_refs, 0)?, taps_t)
            };
            let all_idx_v: Vec<u32> = top_idx_all.flatten_all()?.to_vec1()?;
            let all_val_v: Vec<f32> = top_val_all.flatten_all()?.to_vec1()?;

            let mut target_dists: Vec<Vec<(usize, f32)>> = Vec::with_capacity(n_rows);
            let mut check_recent = recent.clone();
            for r in 0..n_rows {
                let off = r * cand_k;
                let dist = truncated_distribution(
                    &all_idx_v[off..off + cand_k],
                    &all_val_v[off..off + cand_k],
                    &check_recent,
                    cfg,
                );
                target_dists.push(dist);
                if r < draft_k {
                    check_recent.push(draft_rows[r]);
                }
            }

            let mut accepted = 0usize;
            for i in 0..draft_k {
                let chosen = draft_rows[i];
                let p = prob_of(&target_dists[i], chosen);
                let q = prob_of(&draft_dists[i], chosen).max(1e-9);
                let accept_p = (p / q).min(1.0);
                if rng.next_f32() < accept_p {
                    accepted += 1;
                } else {
                    break;
                }
            }

            let bonus_row = if accepted < draft_k {
                sample_residual(&target_dists[accepted], &draft_dists[accepted], &mut rng)
            } else {
                sample_from_dist(&target_dists[draft_k], &mut rng)
            };

            let keep_len = accepted + 1;
            for (c, s_opt) in rt.caches.iter_mut().zip(rt.step_snaps.iter()) {
                match (c, s_opt) {
                    (LayerCache::Full(kv), _) => kv.set_len(pos + keep_len),
                    (LayerCache::Linear(gdn), Some(snaps)) if keep_len < verify_ids.len() => {
                        gdn.restore(&snaps[keep_len - 1])?
                    }
                    _ => {}
                }
            }
            pos += keep_len;

            let kept_taps = taps_t.narrow(1, 0, keep_len)?.contiguous()?;
            drafter.append_taps(&kept_taps)?;

            let mut hit_eos = false;
            for &row in &draft_rows[..accepted] {
                if row == MUSIC_TOKEN_VOCAB {
                    hit_eos = true;
                    break;
                }
                if music_tokens.len() < limit {
                    music_tokens.push(row as u32);
                    recent.push(row);
                }
            }
            if hit_eos || bonus_row == MUSIC_TOKEN_VOCAB {
                break;
            }
            if music_tokens.len() < limit {
                music_tokens.push(bonus_row as u32);
                recent.push(bonus_row);
            }
            anchor_id = self.music_first + bonus_row as u32;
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
        let max_dur = req
            .max_duration
            .unwrap_or(MAX_DURATION_SECONDS)
            .min(MAX_DURATION_SECONDS);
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
