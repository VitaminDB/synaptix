use std::collections::HashSet;
use std::time::Instant;

use synaptix_core::dtype::DType;
use synaptix_core::grad::no_grad;
use synaptix_core::tensor::Tensor;
use synaptix_infer::sampling::{
    GreedySampler, LogitPipeline, MinPProcessor, MultinomialSampler, PresenceFrequencyProcessor,
    ProcessorContext, RepetitionPenaltyProcessor, Sampler, TemperatureProcessor, TopKProcessor,
    TopPProcessor,
};
use synaptix_ops::rng::Philox4x32;

use crate::model::{DecodeState, DecoderModel, KvCache, ModelError};

#[derive(Debug, Clone)]
pub struct GenerationConfig {
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    /// Окно штрафов (`repetition_penalty`, presence/frequency) по хвосту
    /// контекста в токенах. `0` — весь контекст.
    pub repeat_last_n: usize,
    /// Аддитивный штраф за сам факт появления токена в окне (OpenAI-семантика).
    pub presence_penalty: f32,
    /// Аддитивный штраф, пропорциональный числу повторов токена в окне.
    pub frequency_penalty: f32,
    pub seed: u64,
    pub eos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
    pub max_seq: Option<usize>,
    pub prefill_batch: usize,
    /// Ограничение вывода грамматикой (JSON-схема): недопустимые токены
    /// не выбираются. С ним спекулятивные пути (MTP, драфт) выключены.
    pub constraint: Option<SharedConstraint>,
    /// Сила подавления направления отказа на лету (`0.0` — выкл, `1.0` — вкл;
    /// требует `<model>.ablit` рядом с бандлом).
    pub uncensored: f32,
}

/// Общий ограничитель грамматики: сэмплер сдвигает его по каждому токену.
#[derive(Clone)]
pub struct SharedConstraint(pub std::sync::Arc<std::sync::Mutex<synaptix_infer::structured::GrammarMatcher>>);

impl SharedConstraint {
    pub fn new(m: synaptix_infer::structured::GrammarMatcher) -> Self {
        Self(std::sync::Arc::new(std::sync::Mutex::new(m)))
    }

    pub fn lock(&self) -> std::sync::MutexGuard<'_, synaptix_infer::structured::GrammarMatcher> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl std::fmt::Debug for SharedConstraint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SharedConstraint")
    }
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 64,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            repeat_last_n: 0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: 0,
            eos_token_id: None,
            eos_token_ids: Vec::new(),
            max_seq: None,
            prefill_batch: 0,
            constraint: None,
            uncensored: 0.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GenerationStats {
    pub prompt_tokens: usize,
    pub new_tokens: usize,
    pub prefill_ms: u128,
    pub decode_ms: u128,
}

pub trait StreamSink {
    fn on_token(&mut self, token_id: u32) -> bool;

    /// Прервать ли генерацию прямо сейчас. Опрашивается между чанками
    /// префилла — там, где `on_token` ещё не звался ни разу; префилл на
    /// сотни тысяч токенов иначе не останавливался до первого токена.
    /// Прерванный префилл — ошибка с текстом [`INTERRUPTED`]: KV дописан не
    /// до конца, и вызывающий не должен считать промпт посчитанным.
    fn interrupted(&mut self) -> bool {
        false
    }
}

/// Текст ошибки прерванного префилла (см. [`StreamSink::interrupted`]).
pub const INTERRUPTED: &str = "генерация прервана во время префилла";

impl<F: FnMut(u32) -> bool> StreamSink for F {
    fn on_token(&mut self, token_id: u32) -> bool {
        self(token_id)
    }
}

struct NoopSink;

impl StreamSink for NoopSink {
    fn on_token(&mut self, _token_id: u32) -> bool {
        true
    }
}

pub struct TokenSampler {
    pipeline: LogitPipeline,
    sampler: Box<dyn Sampler>,
    rng: Philox4x32,
    context: Vec<u32>,
    step: usize,
    /// Сколько токенов хвоста контекста реально нужно процессорам штрафов:
    /// `None` — штрафы выключены, `Some(0)` — весь контекст, `Some(n)` — окно.
    ///
    /// Нужно не для семантики, а чтобы не копировать весь контекст в
    /// `ProcessorContext` на каждом шаге декода: на промпте агента в 30k
    /// токенов это 120 КБ memcpy и 30k итераций штрафа на каждый токен.
    penalty_window: Option<usize>,
    constraint: Option<SharedConstraint>,
    eos: Vec<u32>,
    /// Сколько лучших кандидатов достаточно для точного выбора (см.
    /// [`TokenSampler::sample_prefiltered`]): `top_k` или 1 у жадного; `None`
    /// — нужен весь словарь (`top_k = 0`, повышающие штрафы).
    prefilter_k: Option<usize>,
}

/// Сколько кандидатов отбирается на карте: с запасом против штрафов, которые
/// сдвигают лучшие токены вниз.
const PREFILTER_CANDIDATES: usize = 256;

impl TokenSampler {
    pub fn new(cfg: &GenerationConfig, prompt_ids: &[u32]) -> Self {
        let penalties_on = cfg.repetition_penalty != 1.0
            || cfg.presence_penalty != 0.0
            || cfg.frequency_penalty != 0.0;
        Self {
            pipeline: build_logit_pipeline(cfg),
            sampler: build_sampler(cfg),
            rng: Philox4x32::new(cfg.seed),
            context: prompt_ids.to_vec(),
            step: 0,
            penalty_window: penalties_on.then_some(cfg.repeat_last_n),
            constraint: cfg.constraint.clone(),
            eos: cfg.eos_token_ids.iter().copied().chain(cfg.eos_token_id).collect(),
            prefilter_k: prefilter_k(cfg),
        }
    }

    /// Хвост контекста для процессоров штрафов (см. `penalty_window`).
    fn penalty_ids(&self) -> Vec<u32> {
        match self.penalty_window {
            None => Vec::new(),
            Some(0) => self.context.clone(),
            Some(n) => self.context[self.context.len().saturating_sub(n)..].to_vec(),
        }
    }

    pub fn sample(&mut self, logits: &Tensor) -> Result<u32, ModelError> {
        if self.constraint.is_none() {
            if let Some(tok) = self.sample_prefiltered(logits)? {
                self.context.push(tok);
                self.step += 1;
                return Ok(tok);
            }
        }
        let mut v = logits
            .to_dtype(DType::F32)
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| ModelError::Forward(e.to_string()))?;
        let ctx = ProcessorContext {
            input_ids: self.penalty_ids(),
            step: self.step,
            batch_idx: 0,
        };
        let tok = match self.constraint.clone() {
            None => self.process_and_sample(&mut v, &ctx)?,
            Some(c) => {
                let mut m = c.lock();
                if m.finished() {
                    // Разбор окончен — только стоп-токен.
                    self.eos.first().copied().unwrap_or(0)
                } else {
                    // Сначала — как обычно; маска (проход по словарю) только
                    // если выбранный токен грамматике не подходит.
                    let raw = v.clone();
                    let mut tok = self.process_and_sample(&mut v, &ctx)?;
                    if !m.allows(tok) {
                        v = raw;
                        m.mask_logits(&mut v);
                        if v.iter().all(|x| *x == f32::NEG_INFINITY) {
                            tok = self.eos.first().copied().unwrap_or(0);
                        } else {
                            let masked = v.clone();
                            tok = self.process_and_sample(&mut v, &ctx)?;
                            if !m.allows(tok) {
                                // Процессоры (top-k/p) отсекли все допустимые —
                                // берём лучший допустимый по маске.
                                tok = argmax_finite(&masked).unwrap_or(tok);
                            }
                        }
                    }
                    m.advance(tok);
                    tok
                }
            }
        };
        self.context.push(tok);
        self.step += 1;
        Ok(tok)
    }

    /// Выбор по лучшим кандидатам, отобранным на карте: на хост едут 256
    /// пар «id, логит» вместо всего словаря, и процессоры (штрафы,
    /// temperature, top-k/p, min-p) идут по 256 значениям, а не по 248k —
    /// на декоде это 1,3 мс хоста на токен. Результат тот же, что у полного
    /// пути: штрафы логиты только понижают, поэтому если хотя бы `k`
    /// кандидатов без штрафа выше 256-го, итоговые `k` лучших — внутри
    /// набора; иначе `None`, и выбор идёт по всему словарю. Генератор
    /// случайных чисел расходуется так же.
    fn sample_prefiltered(&mut self, logits: &Tensor) -> Result<Option<u32>, ModelError> {
        let Some(k) = self.prefilter_k else { return Ok(None) };
        if !logits.device().is_cuda() || logits.numel() <= PREFILTER_CANDIDATES {
            return Ok(None);
        }
        let e = |e: synaptix_core::error::SynaptixError| ModelError::Forward(e.to_string());
        let n = logits.numel();
        let row = logits.flatten_all().and_then(|t| t.to_dtype(DType::F32)).and_then(|t| t.reshape(vec![1, n])).map_err(e)?;
        let valid = Tensor::from_vec(vec![n as u32], vec![1], logits.device()).map_err(e)?;
        let ids_dev = row.topk_wide(&valid, PREFILTER_CANDIDATES).and_then(|t| t.flatten_all()).map_err(e)?;
        let vals = row.index_select(1, &ids_dev).and_then(|t| t.flatten_all()).and_then(|t| t.to_vec1::<f32>()).map_err(e)?;
        let ids = ids_dev.to_vec1::<u32>().map_err(e)?;
        if ids.iter().any(|i| *i as usize >= n) {
            return Ok(None);
        }
        let floor = vals.iter().copied().fold(f32::INFINITY, f32::min);
        let window = self.penalty_ids();
        let slot: std::collections::HashMap<u32, usize> = ids.iter().enumerate().map(|(i, id)| (*id, i)).collect();
        let mut counts = vec![0u32; ids.len()];
        for t in &window {
            if let Some(&i) = slot.get(t) {
                counts[i] += 1;
            }
        }
        let clean = vals.iter().zip(&counts).filter(|(v, c)| **c == 0 && v.is_finite() && **v > floor).count();
        if clean < k {
            return Ok(None);
        }
        let mut compact = vals;
        let compact_ids: Vec<u32> = counts
            .iter()
            .enumerate()
            .flat_map(|(i, c)| std::iter::repeat_n(i as u32, *c as usize))
            .collect();
        let ctx = ProcessorContext { input_ids: compact_ids, step: self.step, batch_idx: 0 };
        let pick = self.process_and_sample(&mut compact, &ctx)?;
        Ok(ids.get(pick as usize).copied())
    }

    fn process_and_sample(&mut self, v: &mut Vec<f32>, ctx: &ProcessorContext) -> Result<u32, ModelError> {
        self.pipeline
            .process(v, ctx)
            .map_err(|e| ModelError::Forward(e.to_string()))?;
        self.sampler
            .sample(v, &mut self.rng)
            .map_err(|e| ModelError::Forward(e.to_string()))
    }

    pub fn probs(&mut self, logits: &Tensor) -> Result<Vec<f32>, ModelError> {
        let mut v = logits
            .to_dtype(DType::F32)
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| ModelError::Forward(e.to_string()))?;
        let ctx = ProcessorContext {
            input_ids: self.penalty_ids(),
            step: self.step,
            batch_idx: 0,
        };
        self.pipeline
            .process(&mut v, &ctx)
            .map_err(|e| ModelError::Forward(e.to_string()))?;
        let max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for x in v.iter_mut() {
            *x = if x.is_finite() { (*x - max).exp() } else { 0.0 };
            sum += *x;
        }
        if sum > 0.0 {
            for x in v.iter_mut() {
                *x /= sum;
            }
        }
        Ok(v)
    }

    pub fn sample_from_probs(&mut self, probs: &[f32]) -> u32 {
        let u = self.rng.next_f32_uniform();
        let mut acc = 0.0f32;
        for (i, p) in probs.iter().enumerate() {
            acc += *p;
            if u <= acc {
                return i as u32;
            }
        }
        probs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i as u32)
            .unwrap_or(0)
    }

    pub fn uniform(&mut self) -> f32 {
        self.rng.next_f32_uniform()
    }

    pub fn commit(&mut self, tok: u32) {
        self.context.push(tok);
        self.step += 1;
    }
}

fn argmax_finite(v: &[f32]) -> Option<u32> {
    v.iter()
        .enumerate()
        .filter(|(_, x)| x.is_finite())
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i as u32)
}

pub fn eos_set(cfg: &GenerationConfig) -> HashSet<u32> {
    let mut eos: HashSet<u32> = cfg.eos_token_ids.iter().copied().collect();
    if let Some(e) = cfg.eos_token_id {
        eos.insert(e);
    }
    eos
}

pub fn generate(
    model: &DecoderModel,
    prompt_ids: &[u32],
    cfg: &GenerationConfig,
) -> Result<(Vec<u32>, GenerationStats), ModelError> {
    let mut sink = NoopSink;
    generate_streaming(model, prompt_ids, cfg, &mut sink)
}

pub fn generate_streaming(
    model: &DecoderModel,
    prompt_ids: &[u32],
    cfg: &GenerationConfig,
    sink: &mut dyn StreamSink,
) -> Result<(Vec<u32>, GenerationStats), ModelError> {
    if prompt_ids.is_empty() {
        return Err(ModelError::Forward("empty prompt".into()));
    }
    let kv_max = cfg.max_seq.unwrap_or(prompt_ids.len() + cfg.max_new_tokens);
    let mut kv = model.make_kv_cache(1, kv_max)?;
    generate_streaming_resume(model, &mut kv, prompt_ids, cfg, sink)
}

/// Как [`generate_streaming`], но prefill начинается с `kv.seq_len` (prefix-KV-кэш):
/// первые `kv.seq_len` токенов промпта считаются уже материализованными в `kv`
/// (caller гарантирует совпадение). Прифилливается только хвост `prompt_ids[seq..]`
/// — для него обязан остаться ≥1 токен. Decode дописывает в тот же `kv`.
pub fn generate_streaming_resume(
    model: &DecoderModel,
    kv: &mut KvCache,
    prompt_ids: &[u32],
    cfg: &GenerationConfig,
    sink: &mut dyn StreamSink,
) -> Result<(Vec<u32>, GenerationStats), ModelError> {
    if prompt_ids.is_empty() {
        return Err(ModelError::Forward("empty prompt".into()));
    }
    if model.npu_decode_ready() {
        return generate_step_streaming_resume(model, kv, prompt_ids, cfg, sink);
    }
    let device = model.device;
    let prompt_len = prompt_ids.len();
    let prefix = kv.seq_len.min(prompt_len.saturating_sub(1));
    kv.seq_len = prefix;

    let eos = eos_set(cfg);
    let mut sampler = TokenSampler::new(cfg, prompt_ids);

    let chunk = if cfg.prefill_batch == 0 {
        prompt_len
    } else {
        cfg.prefill_batch.max(1)
    };
    // Кольцевой KV sliding-слоёв не примет чанк длиннее своего запаса.
    let chunk = match model.max_prefill_chunk() {
        Some(cap) => chunk.min(cap),
        None => chunk,
    };
    // MoE с экспертами в RAM: кэш экспертов под префилл уступает место
    // активациям чанка, под декод — забирает почти всё.
    model.fit_expert_cache(chunk.min(prompt_len - prefix));
    let t0 = Instant::now();
    let mut last_logits: Option<Tensor> = None;
    let mut off = prefix;
    while off < prompt_len {
        // Stop посреди длинного префилла: между чанками, а не только
        // после первого токена (на 100k+ токенов префилл идёт минутами).
        if sink.interrupted() {
            return Err(ModelError::Forward(INTERRUPTED.into()));
        }
        let end = (off + chunk).min(prompt_len);
        let slice = &prompt_ids[off..end];
        let t = Tensor::from_vec(slice.to_vec(), vec![1usize, slice.len()], device)
            .map_err(|e| ModelError::Forward(e.to_string()))?;
        let logits = no_grad(|| model.forward(&t, &mut *kv))?;
        last_logits = Some(logits);
        crate::prefill_progress::add(end - off);
        off = end;
    }
    let prefill_ms = t0.elapsed().as_millis();
    let logits = last_logits.expect("prompt non-empty checked above");

    let mut out: Vec<u32> = Vec::with_capacity(cfg.max_new_tokens);
    // Потолок 0 — только префилл (например, прогрев кэша): раньше первый
    // токен сэмплировался и отдавался всё равно.
    if cfg.max_new_tokens == 0 {
        let stats = GenerationStats { prompt_tokens: prompt_len, new_tokens: 0, prefill_ms, decode_ms: 0 };
        return Ok((out, stats));
    }
    let first = sampler.sample(&logits)?;
    out.push(first);
    let mut cancelled = !sink.on_token(first);

    model.fit_expert_cache(1);
    let dec_t0 = Instant::now();
    while !cancelled && out.len() < cfg.max_new_tokens {
        let last = *out.last().unwrap();
        if eos.contains(&last) {
            break;
        }
        let t = Tensor::from_vec(vec![last], vec![1usize, 1], device)
            .map_err(|e| ModelError::Forward(e.to_string()))?;
        let logits = no_grad(|| model.forward(&t, &mut *kv))?;
        let tok = sampler.sample(&logits)?;
        out.push(tok);
        cancelled = !sink.on_token(tok);
    }
    let decode_ms = dec_t0.elapsed().as_millis();

    let stats = GenerationStats {
        prompt_tokens: prompt_len,
        new_tokens: out.len(),
        prefill_ms,
        decode_ms,
    };
    Ok((out, stats))
}

/// Как [`generate_streaming_resume`], но шаг декода захватывается CUDA-графом
/// и дальше только реплеится: десятки мелких запусков ядер на токен
/// сливаются в один. Префилл — обычный чанками. Позиция и токен шага живут в
/// device-буферах [`crate::model::DecodeState`], поэтому граф годится и для
/// квантованного (MXFP8) KV: append и flash-декод читают длину оттуда же, а
/// число сплитов считается от ёмкости кэша, не от текущей длины.
///
/// Требует [`DecoderModel::graph_decode_supported`]; иначе — ошибка, и
/// вызывающий идёт обычным путём.
pub fn generate_step_streaming_resume(
    model: &DecoderModel,
    kv: &mut KvCache,
    prompt_ids: &[u32],
    cfg: &GenerationConfig,
    sink: &mut dyn StreamSink,
) -> Result<(Vec<u32>, GenerationStats), ModelError> {
    let prompt_len = prompt_ids.len();
    let prefix = kv.seq_len.min(prompt_len.saturating_sub(1));
    let eos = eos_set(cfg);
    let mut sampler = TokenSampler::new(cfg, prompt_ids);
    let mut state = model.make_decode_state()?;
    let max_seq = kv.max_seq;
    let step = |state: &mut DecodeState, kv: &mut KvCache, tok: u32, pos: usize| -> Result<Vec<f32>, ModelError> {
        if pos >= max_seq {
            return Err(ModelError::Shape(format!("KV overflow: позиция {pos} при max_seq {max_seq}")));
        }
        state.update(tok, pos as u32)?;
        no_grad(|| model.forward_decode_dev(state, kv))?;
        state
            .logits
            .to_dtype(synaptix_core::dtype::DType::F32)
            .and_then(|t| t.to_device(synaptix_core::device::Device::Cpu))
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| ModelError::Forward(e.to_string()))
    };
    let t0 = Instant::now();
    let mut last = Vec::new();
    for (i, &tok) in prompt_ids[prefix..].iter().enumerate() {
        if sink.interrupted() {
            return Err(ModelError::Forward(INTERRUPTED.into()));
        }
        last = step(&mut state, kv, tok, prefix + i)?;
    }
    kv.seq_len = prompt_len;
    let prefill_ms = t0.elapsed().as_millis();
    let mut out: Vec<u32> = Vec::with_capacity(cfg.max_new_tokens);
    if cfg.max_new_tokens == 0 {
        return Ok((out, GenerationStats { prompt_tokens: prompt_len, new_tokens: 0, prefill_ms, decode_ms: 0 }));
    }
    let vocab = last.len();
    let as_tensor = |v: Vec<f32>| {
        Tensor::from_vec(v, vec![1usize, vocab], synaptix_core::device::Device::Cpu).map_err(|e| ModelError::Forward(e.to_string()))
    };
    let first = sampler.sample(&as_tensor(last)?)?;
    out.push(first);
    let mut cancelled = !sink.on_token(first);
    let dec_t0 = Instant::now();
    while !cancelled && out.len() < cfg.max_new_tokens {
        let tok = *out.last().unwrap();
        if eos.contains(&tok) {
            break;
        }
        let pos = prompt_len + out.len() - 1;
        let logits = step(&mut state, kv, tok, pos)?;
        kv.seq_len = pos + 1;
        let next = sampler.sample(&as_tensor(logits)?)?;
        out.push(next);
        cancelled = !sink.on_token(next);
    }
    let decode_ms = dec_t0.elapsed().as_millis();
    let new_tokens = out.len();
    Ok((out, GenerationStats { prompt_tokens: prompt_len, new_tokens, prefill_ms, decode_ms }))
}

pub fn generate_graph_streaming_resume(
    model: &DecoderModel,
    kv: &mut KvCache,
    prompt_ids: &[u32],
    cfg: &GenerationConfig,
    sink: &mut dyn StreamSink,
) -> Result<(Vec<u32>, GenerationStats), ModelError> {
    use synaptix_core::device::Device;
    use synaptix_infer::graph_capture::GraphCapturer;
    use synaptix_infer::InferError;

    if prompt_ids.is_empty() {
        return Err(ModelError::Forward("empty prompt".into()));
    }
    let ord = match model.device {
        Device::Cuda(o) => o,
        _ => return Err(ModelError::Forward("graph decode: нужна CUDA".into())),
    };
    if !model.graph_decode_supported() {
        return Err(ModelError::Forward("graph decode: профиль модели не поддержан".into()));
    }
    let device = model.device;
    let prompt_len = prompt_ids.len();
    let prefix = kv.seq_len.min(prompt_len.saturating_sub(1));
    kv.seq_len = prefix;

    let eos = eos_set(cfg);
    let mut sampler = TokenSampler::new(cfg, prompt_ids);
    let chunk = if cfg.prefill_batch == 0 { prompt_len } else { cfg.prefill_batch.max(1) };
    let chunk = match model.max_prefill_chunk() {
        Some(cap) => chunk.min(cap),
        None => chunk,
    };
    model.fit_expert_cache(chunk.min(prompt_len - prefix));
    let t0 = Instant::now();
    let mut last_logits: Option<Tensor> = None;
    let mut off = prefix;
    while off < prompt_len {
        if sink.interrupted() {
            return Err(ModelError::Forward(INTERRUPTED.into()));
        }
        let end = (off + chunk).min(prompt_len);
        let slice = &prompt_ids[off..end];
        let t = Tensor::from_vec(slice.to_vec(), vec![1usize, slice.len()], device)
            .map_err(|e| ModelError::Forward(e.to_string()))?;
        last_logits = Some(no_grad(|| model.forward(&t, &mut *kv))?);
        crate::prefill_progress::add(end - off);
        off = end;
    }
    let prefill_ms = t0.elapsed().as_millis();
    let logits = last_logits.expect("prompt non-empty checked above");

    let mut out: Vec<u32> = Vec::with_capacity(cfg.max_new_tokens);
    if cfg.max_new_tokens == 0 {
        let stats = GenerationStats { prompt_tokens: prompt_len, new_tokens: 0, prefill_ms, decode_ms: 0 };
        return Ok((out, stats));
    }
    let tok0 = sampler.sample(&logits)?;
    out.push(tok0);
    let mut cancelled = !sink.on_token(tok0);
    let finish = |out: &Vec<u32>, kv: &mut KvCache, decode_ms: u128| {
        // Записаны позиции [0, L + out.len() - 1): промпт и все токены, кроме
        // последнего — его ещё никто не обработал.
        kv.seq_len = (prompt_len + out.len() - 1).min(kv.max_seq);
        GenerationStats { prompt_tokens: prompt_len, new_tokens: out.len(), prefill_ms, decode_ms }
    };
    if cancelled || out.len() >= cfg.max_new_tokens || eos.contains(&tok0) {
        let stats = finish(&out, kv, 0);
        return Ok((out, stats));
    }

    model.fit_expert_cache(1);
    let stream = synaptix_core::device::cuda::default_stream(ord)
        .map_err(|e| ModelError::Forward(format!("stream: {e}")))?;
    let dec_t0 = Instant::now();
    // Кольцевой KV sliding-слоёв: окно сдвигает хост ДО запуска графа, в граф
    // уходят уже device-резидентные позиция и длина кольца.
    let start0 = model.ring_prepare_decode(kv, prompt_len)?;
    let key = model.graph_weights_key();
    // Жадный выбор без штрафов и грамматики: argmax считает карта внутри
    // графа, хост читает 4 байта вместо всей строки логитов (приведение к
    // F32, копия ~0,5 МБ и проход по словарю на CPU стоили до полумиллисекунды
    // на токен). Правило то же, что у `GreedySampler`.
    let mut tok_dev = if greedy_on_device(cfg) { Tensor::zeros(vec![1usize], DType::U32, device).ok() } else { None };
    let argmax_into = |logits: &Tensor, out: &mut Tensor| -> Result<(), ModelError> {
        logits
            .reshape(vec![1usize, logits.numel()])
            .and_then(|l| l.argmax_rows_into(out))
            .map_err(|e| ModelError::Forward(format!("argmax на карте: {e}")))
    };
    // Граф прошлого хода над этим же кэшем и теми же весами — только реплей:
    // прогрев и захват стоят 0.1–0.4 с на ход, на коротких ответах агента
    // дороже самого декода. С argmax на карте граф свой — кэш не берём.
    let cached = if tok_dev.is_some() { None } else { kv.decode_graph.take_valid(key) };
    let (graph, mut state) = match cached {
        Some(c) => {
            let mut state = c.state;
            state.update_ring(tok0, prompt_len as u32, start0 as u32)?;
            c.graph
                .launch()
                .map_err(|e| ModelError::Forward(format!("graph launch: {e:?}")))?;
            stream
                .synchronize()
                .map_err(|e| ModelError::Forward(format!("sync post-launch: {e:?}")))?;
            (c.graph, state)
        }
        None => {
            let mut state = model.make_decode_state()?;
            state.update_ring(tok0, prompt_len as u32, start0 as u32)?;
            // Argmax на карте — только если backend его умеет (проба до захвата).
            if let Some(t) = tok_dev.as_mut() {
                if argmax_into(&state.logits, t).is_err() {
                    tok_dev = None;
                }
            }
            // Прогрев (3 прогона) и захват идемпотентны: все пишут слот L тем же tok0.
            let mut capturer = GraphCapturer::new(3);
            let graph = {
                let state_ref = &mut state;
                let kv_ref = &mut *kv;
                let tok_ref = &mut tok_dev;
                no_grad(|| {
                    capturer.capture_with(&stream, |_s| {
                        model
                            .forward_decode_dev(state_ref, kv_ref)
                            .map_err(|e| InferError::Other(e.to_string()))?;
                        if let Some(t) = tok_ref.as_mut() {
                            argmax_into(&state_ref.logits, t).map_err(|e| InferError::Other(e.to_string()))?;
                        }
                        Ok(())
                    })
                })
            }
            .map_err(|e| ModelError::Forward(format!("graph capture: {e}")))?;
            let _ = graph.upload();
            (graph, state)
        }
    };

    let next = |state: &DecodeState, sampler: &mut TokenSampler| -> Result<u32, ModelError> {
        match &tok_dev {
            Some(t) => {
                let v = t
                    .to_device(Device::Cpu)
                    .and_then(|h| h.to_vec1::<u32>())
                    .map_err(|e| ModelError::Forward(format!("argmax на карте: {e}")))?;
                match v.first().copied() {
                    Some(tok) if tok != u32::MAX => {
                        sampler.commit(tok);
                        Ok(tok)
                    }
                    _ => sampler.sample(&state.logits),
                }
            }
            None => sampler.sample(&state.logits),
        }
    };
    let tok1 = next(&state, &mut sampler)?;
    out.push(tok1);
    cancelled = !sink.on_token(tok1);
    while !cancelled && out.len() < cfg.max_new_tokens {
        let last = *out.last().unwrap();
        if eos.contains(&last) {
            break;
        }
        let pos = (prompt_len + out.len() - 1) as u32;
        if (pos as usize) >= kv.max_seq {
            break;
        }
        let start = model.ring_prepare_decode(kv, pos as usize)?;
        state.update_ring(last, pos, start as u32)?;
        graph
            .launch()
            .map_err(|e| ModelError::Forward(format!("graph launch: {e:?}")))?;
        // Запись логитов графом не отслеживается событиями — без барьера
        // чтение на хост обогнало бы реплей.
        stream
            .synchronize()
            .map_err(|e| ModelError::Forward(format!("sync post-launch: {e:?}")))?;
        let tok = next(&state, &mut sampler)?;
        out.push(tok);
        cancelled = !sink.on_token(tok);
    }
    let stats = finish(&out, kv, dec_t0.elapsed().as_millis());
    if tok_dev.is_none() {
        kv.decode_graph.put(crate::model::CachedDecodeGraph { graph, state, weights_key: key });
    }
    Ok((out, stats))
}

/// [`generate_graph_streaming_resume`] со свежим кэшем.
pub fn generate_graph_streaming(
    model: &DecoderModel,
    prompt_ids: &[u32],
    cfg: &GenerationConfig,
    sink: &mut dyn StreamSink,
) -> Result<(Vec<u32>, GenerationStats), ModelError> {
    let kv_max = cfg.max_seq.unwrap_or(prompt_ids.len() + cfg.max_new_tokens);
    let mut kv = model.make_kv_cache(1, kv_max)?;
    generate_graph_streaming_resume(model, &mut kv, prompt_ids, cfg, sink)
}

/// Жадный выбор, который можно отдать карте: температура 0, без штрафов и
/// грамматики. `SYN_DEVICE_ARGMAX=0` — прежний выбор на хосте.
fn greedy_on_device(cfg: &GenerationConfig) -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let off = *OFF.get_or_init(|| std::env::var("SYN_DEVICE_ARGMAX").as_deref() == Ok("0"));
    !off && cfg.temperature <= 0.0
        && cfg.repetition_penalty == 1.0
        && cfg.presence_penalty == 0.0
        && cfg.frequency_penalty == 0.0
        && cfg.constraint.is_none()
}

fn build_logit_pipeline(cfg: &GenerationConfig) -> LogitPipeline {
    let mut p = LogitPipeline::new();
    if cfg.repetition_penalty != 1.0 {
        p = p.add(RepetitionPenaltyProcessor {
            penalty: cfg.repetition_penalty,
            last_n: cfg.repeat_last_n,
        });
    }
    if cfg.presence_penalty != 0.0 || cfg.frequency_penalty != 0.0 {
        p = p.add(PresenceFrequencyProcessor {
            presence: cfg.presence_penalty,
            frequency: cfg.frequency_penalty,
            last_n: cfg.repeat_last_n,
        });
    }
    if cfg.temperature > 0.0 && cfg.temperature != 1.0 {
        p = p.add(TemperatureProcessor { temperature: cfg.temperature });
    }
    if cfg.top_k > 0 {
        p = p.add(TopKProcessor { k: cfg.top_k });
    }
    if cfg.top_p < 1.0 {
        p = p.add(TopPProcessor { p: cfg.top_p });
    }
    if cfg.min_p > 0.0 {
        p = p.add(MinPProcessor { min_p: cfg.min_p });
    }
    p
}

/// См. [`TokenSampler::sample_prefiltered`]: отбор кандидатов точен, пока
/// процессоры только понижают логиты и смотрят на `top_k` лучших.
fn prefilter_k(cfg: &GenerationConfig) -> Option<usize> {
    let lowering = cfg.repetition_penalty >= 1.0 && cfg.presence_penalty >= 0.0 && cfg.frequency_penalty >= 0.0;
    if !lowering || cfg.constraint.is_some() {
        return None;
    }
    if cfg.temperature <= 0.0 {
        return Some(1);
    }
    (cfg.top_k > 0 && cfg.top_k <= PREFILTER_CANDIDATES / 4).then_some(cfg.top_k)
}

fn build_sampler(cfg: &GenerationConfig) -> Box<dyn Sampler> {
    if cfg.temperature <= 0.0 {
        Box::new(GreedySampler)
    } else {
        Box::new(MultinomialSampler)
    }
}
