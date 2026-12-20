use serde::Deserialize;
use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::error::SynaptixError;
use synaptix_core::tensor::Tensor;
use synaptix_llm_common::model::{DecoderModel, ModelError};
use synaptix_llm_common::weights::{QLinear, WeightSource};
use synaptix_ops::attention::softmax::scaled_dot_attention;
use synaptix_ops::norm::rms_norm::rms_norm;
use synaptix_ops::pos::rope::{apply_rope_range, RopeLayout};
use synaptix_ops::pos::rope_cache::RopeCache;

pub const DFLASH_COMPONENT: &str = "dflash";
/// Имена тензоров внутри компонента уже несут префикс компонента —
/// `syn-pack --component dflash:<dir>:dflash` пишет их как `dflash.<orig>`.
pub const DFLASH_PREFIX: &str = "dflash";

const RING_SLACK: usize = 2048;

#[derive(Debug, Clone, Deserialize)]
struct RopeParams {
    #[serde(default = "default_theta")]
    rope_theta: f32,
}

fn default_theta() -> f32 {
    500_000.0
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
struct RawConfig {
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    rms_norm_eps: f32,
    sliding_window: usize,
    block_size: usize,
    mask_token_id: u32,
    target_layer_ids: Vec<usize>,
    max_position_embeddings: usize,
    layer_types: Vec<String>,
    rope_parameters: RopeParams,
    /// DFlash-2: параметры блока, свёрток и селектора — во вложенном объекте.
    dflash_config: Option<RawDFlash2>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawDFlash2 {
    block_size: Option<usize>,
    mask_token_id: Option<u32>,
    target_layer_ids: Option<Vec<usize>>,
    #[serde(default)]
    conv_kernel_size: usize,
    #[serde(default)]
    conv_group_size: usize,
    #[serde(default)]
    selector_rank: usize,
    #[serde(default)]
    selector_top_k: usize,
}

impl Default for RawConfig {
    fn default() -> Self {
        Self {
            hidden_size: 6656,
            intermediate_size: 19_968,
            num_hidden_layers: 5,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            head_dim: 128,
            rms_norm_eps: 1.0e-5,
            sliding_window: 2048,
            block_size: 16,
            mask_token_id: 201_818,
            target_layer_ids: vec![1, 13, 25, 37, 49],
            max_position_embeddings: 131_072,
            layer_types: Vec::new(),
            rope_parameters: RopeParams { rope_theta: default_theta() },
            dflash_config: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DFlashConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub sliding_window: usize,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub target_layer_ids: Vec<usize>,
    pub max_position_embeddings: usize,
    pub rope_theta: f32,
    /// DFlash-2: отводы динамической свёртки по блоку (0 — свёрток нет) и
    /// ширина группы каналов с общим коэффициентом.
    pub conv_taps: usize,
    pub conv_group: usize,
    /// DFlash-2: ранг таблиц переходов селектора и число кандидатов на
    /// позицию (0 — селектора нет, черновик — argmax каждой позиции).
    pub selector_rank: usize,
    pub selector_top_k: usize,
}

impl DFlashConfig {
    pub fn from_hf_bytes(bytes: &[u8]) -> Result<Self, ModelError> {
        let raw: RawConfig = serde_json::from_slice(bytes)
            .map_err(|e| ModelError::Load(format!("dflash config: {e}")))?;
        if !raw.layer_types.is_empty()
            && raw.layer_types.iter().any(|t| t != "sliding_attention")
        {
            return Err(ModelError::Load(
                "dflash: поддержаны только sliding_attention-слои".into(),
            ));
        }
        if raw.num_attention_heads % raw.num_key_value_heads != 0 {
            return Err(ModelError::Load("dflash: GQA heads % kv_heads != 0".into()));
        }
        let mut raw = raw;
        let v2 = raw.dflash_config.take();
        if let Some(d) = &v2 {
            if let Some(b) = d.block_size {
                raw.block_size = b;
            }
            if let Some(m) = d.mask_token_id {
                raw.mask_token_id = m;
            }
            if let Some(t) = &d.target_layer_ids {
                raw.target_layer_ids = t.clone();
            }
        }
        if raw.block_size < 2 {
            return Err(ModelError::Load("dflash: block_size < 2".into()));
        }
        let (conv_taps, conv_group, selector_rank, selector_top_k) =
            v2.map(|d| (d.conv_kernel_size, d.conv_group_size, d.selector_rank, d.selector_top_k)).unwrap_or_default();
        if conv_taps > 0 && (conv_group == 0 || raw.hidden_size % conv_group != 0) {
            return Err(ModelError::Load("dflash: conv_group_size не делит hidden_size".into()));
        }
        Ok(Self {
            conv_taps,
            conv_group,
            selector_rank,
            selector_top_k,
            hidden_size: raw.hidden_size,
            intermediate_size: raw.intermediate_size,
            num_hidden_layers: raw.num_hidden_layers,
            num_attention_heads: raw.num_attention_heads,
            num_key_value_heads: raw.num_key_value_heads,
            head_dim: raw.head_dim,
            rms_norm_eps: raw.rms_norm_eps,
            sliding_window: raw.sliding_window,
            block_size: raw.block_size,
            mask_token_id: raw.mask_token_id,
            target_layer_ids: raw.target_layer_ids,
            max_position_embeddings: raw.max_position_embeddings,
            rope_theta: raw.rope_parameters.rope_theta,
        })
    }

    /// Сколько токенов драфтер предлагает за один forward: блок минус anchor.
    pub fn draft_len(&self) -> usize {
        self.block_size - 1
    }
}

struct Layer {
    input_norm: Tensor,
    post_attn_norm: Tensor,
    q_proj: QLinear,
    k_proj: QLinear,
    v_proj: QLinear,
    o_proj: QLinear,
    q_norm: Tensor,
    k_norm: Tensor,
    gate_proj: QLinear,
    up_proj: QLinear,
    down_proj: QLinear,
    attn_conv: Option<BlockConv>,
    mlp_conv: Option<BlockConv>,
}

/// DFlash-2: динамическая групповая свёртка по позициям блока вокруг
/// подслоя. Одна проекция входа подслоя даёт коэффициенты свёртки и входа,
/// и выхода (`[2, taps, groups]` на позицию) поверх обучаемой базы
/// `base [2, taps, hidden]`; коэффициент группы общий для её каналов.
struct BlockConv {
    base: Tensor,
    proj: QLinear,
    taps: usize,
    groups: usize,
    group: usize,
}

impl BlockConv {
    /// Коэффициенты обеих сторон для блока `x [1, bs, H]`: `[bs, 2, taps, H]`.
    fn coefficients(&self, x: &Tensor) -> Result<Tensor, SynaptixError> {
        let bs = x.dims()[1];
        let h = self.groups * self.group;
        let delta = self.proj.forward(x).map_err(|e| SynaptixError::Unsupported(Box::leak(e.to_string().into_boxed_str())))?;
        let delta = delta.reshape(vec![bs, 2, self.taps, self.groups, 1])?;
        let ones = Tensor::ones(vec![1, 1, 1, 1, self.group], delta.dtype(), delta.device())?;
        let delta = delta.broadcast_mul(&ones)?.reshape(vec![bs, 2, self.taps, h])?;
        delta.broadcast_add(&self.base.unsqueeze(0)?)
    }

    /// `out[i] = Σ_tap coef[i, side, tap] · x[i - tap]` (за началом блока — 0).
    fn apply(&self, x: &Tensor, coef: &Tensor, side: usize) -> Result<Tensor, SynaptixError> {
        let d = x.dims().to_vec();
        let (bs, h) = (d[1], d[2]);
        let x2 = x.contiguous()?.reshape(vec![bs, h])?;
        let c = coef.narrow(1, side, 1)?;
        let tap_row = |tap: usize| c.narrow(2, tap, 1).and_then(|t| t.contiguous()).and_then(|t| t.reshape(vec![bs, h]));
        let mut out = tap_row(0)?.mul(&x2)?;
        for tap in 1..self.taps.min(bs) {
            let zeros = Tensor::zeros(vec![tap, h], x2.dtype(), x2.device())?;
            let head = x2.narrow(0, 0, bs - tap)?;
            let shifted = Tensor::cat(&[&zeros, &head], 0)?;
            let ct = tap_row(tap)?;
            out = out.add(&ct.mul(&shifted)?)?;
        }
        out.reshape(d)
    }
}

/// DFlash-2: выбор пути черновика по решётке кандидатов. Для позиции `e`
/// кандидаты — top-k сырых логитов головы target'а; переход от кандидата
/// `p` предыдущей позиции (у первой — anchor) к кандидату `c` стоит
/// `unary[e, c] + ⟨A[pred] ⊙ P(h_e), B[c]⟩`. Таблицы `A`/`B` `[vocab, r]`
/// лежат в RAM: читаются лишь строки кандидатов.
struct Selector {
    pred: Vec<u16>,
    succ: Vec<u16>,
    proj: QLinear,
    rank: usize,
    top_k: usize,
}

#[inline]
fn bf16_at(v: &[u16], i: usize) -> f32 {
    f32::from_bits((v[i] as u32) << 16)
}

impl Selector {
    /// Жадный путь (temperature 0): `ids`/`unary` — `[slots, k]`, `hp` —
    /// `[slots, r]` (проекция hidden позиции), `anchor` — подтверждённый токен.
    fn greedy_path(&self, ids: &[u32], unary: &[f32], hp: &[f32], anchor: u32, slots: usize) -> Vec<u32> {
        let (k, r) = (self.top_k, self.rank);
        let row = |tab: &[u16], id: u32| -> Vec<f32> {
            let o = id as usize * r;
            (0..r).map(|j| bf16_at(tab, o + j)).collect()
        };
        let mut path = Vec::with_capacity(slots);
        let mut prev = anchor;
        for e in 0..slots {
            let a = row(&self.pred, prev);
            let w: Vec<f32> = (0..r).map(|j| a[j] * hp[e * r + j]).collect();
            let mut best = (f32::NEG_INFINITY, 0usize);
            for c in 0..k {
                let b = row(&self.succ, ids[e * k + c]);
                let s = unary[e * k + c] + w.iter().zip(&b).map(|(x, y)| x * y).sum::<f32>();
                if s > best.0 {
                    best = (s, c);
                }
            }
            prev = ids[e * k + best.1];
            path.push(prev);
        }
        path
    }
}

pub struct DFlashCache {
    k: Vec<Tensor>,
    v: Vec<Tensor>,
    /// Позиций контекста в буфере (без диффузионного окна).
    len: usize,
    /// Абсолютная позиция первого слота буфера (ring).
    start: usize,
    cap: usize,
}

impl DFlashCache {
    pub fn reset(&mut self) {
        self.len = 0;
        self.start = 0;
    }

    /// Откатить контекст к абсолютной позиции `pos`: точка возврата префикс-KV
    /// стоит на конце промпта, а декод успел дописать в кэш дальше.
    /// `false` — позиция уже вне окна (буфер прокрутился), контекст драфтера
    /// придётся набирать заново.
    pub fn truncate_to(&mut self, pos: usize) -> bool {
        if pos < self.start || pos > self.start + self.len {
            return false;
        }
        self.len = pos - self.start;
        true
    }

    pub fn context_len(&self) -> usize {
        self.len
    }

    pub fn context_start(&self) -> usize {
        self.start
    }

    /// Переселить буфер драфтера в host-RAM (см.
    /// `KvCache::park_to_host`): на время вложенной генерации кэш
    /// префикс-KV не должен держать VRAM.
    pub fn park_to_host(&mut self) -> Result<usize, ModelError> {
        let mut moved = 0;
        for t in self.k.iter_mut().chain(self.v.iter_mut()) {
            if t.device() == Device::Cpu {
                continue;
            }
            moved += t.dtype().bytes_for_numel(t.numel());
            *t = t
                .to_device(Device::Cpu)
                .map_err(|e| ModelError::Forward(e.to_string()))?;
        }
        Ok(moved)
    }

    pub fn unpark_to(&mut self, device: Device) -> Result<usize, ModelError> {
        let mut moved = 0;
        for t in self.k.iter_mut().chain(self.v.iter_mut()) {
            if t.device() == device {
                continue;
            }
            moved += t.dtype().bytes_for_numel(t.numel());
            *t = t
                .to_device(device)
                .map_err(|e| ModelError::Forward(e.to_string()))?;
        }
        Ok(moved)
    }

    /// Сколько VRAM держит буфер драфтера прямо сейчас.
    pub fn device_bytes(&self) -> usize {
        self.k
            .iter()
            .chain(self.v.iter())
            .filter(|t| t.device() != Device::Cpu)
            .map(|t| t.dtype().bytes_for_numel(t.numel()))
            .sum()
    }
}

pub struct DFlashModule {
    pub config: DFlashConfig,
    layers: Vec<Layer>,
    selector: Option<Selector>,
    enc_fc: QLinear,
    enc_norm: Tensor,
    final_norm: Tensor,
    rope: RopeCache,
    device: Device,
    compute: DType,
}

/// Веса драфтера лежат отдельным компонентом бандла (`tensors:dflash`) — со
/// своими, не префиксованными именами (`encoder.fc.weight`, `layers.N.*`).
pub struct BundleDFlashWeights {
    loader: synaptix_io::weights::syn_bundle::SynBundleLoader,
}

impl BundleDFlashWeights {
    pub fn open(path: impl AsRef<std::path::Path>, device: Device) -> Result<Self, ModelError> {
        let loader = synaptix_io::weights::syn_bundle::SynBundleLoader::open(path)
            .map_err(|e| ModelError::Load(e.to_string()))?
            .with_component(DFLASH_COMPONENT)
            .with_device(device);
        Ok(Self { loader })
    }
}

impl WeightSource for BundleDFlashWeights {
    fn tensor(&self, key: &str, device: Device, dtype: DType) -> Result<Tensor, ModelError> {
        use synaptix_io::weights::WeightLoader;
        self.loader
            .load_to(key, device, dtype)
            .map_err(|e| ModelError::Load(format!("dflash {key}: {e}")))
    }

    fn contains(&self, key: &str) -> bool {
        use synaptix_io::weights::WeightLoader;
        self.loader.names().iter().any(|n| *n == key)
    }

    /// Готовый квант-вес (заводской NVFP4 драфтера DFlash-2).
    fn quant(&self, key: &str, device: Device) -> Option<Result<synaptix_core::tensor::quant::QuantWeight, ModelError>> {
        self.loader.load_quant(key, device).map(|r| r.map_err(|e| ModelError::Load(format!("dflash {key}: {e}"))))
    }
}

/// Проекция контекста: `encoder.fc` у DFlash, `fc` у DFlash-2.
fn fc_names(weights: &dyn WeightSource) -> Option<(String, String)> {
    let v1 = (format!("{DFLASH_PREFIX}.encoder.fc.weight"), format!("{DFLASH_PREFIX}.encoder.output_norm_enc.weight"));
    let v2 = (format!("{DFLASH_PREFIX}.fc.weight"), format!("{DFLASH_PREFIX}.hidden_norm.weight"));
    [v1, v2].into_iter().find(|(fc, _)| weights.contains(fc))
}

pub fn present(weights: &dyn WeightSource) -> bool {
    fc_names(weights).is_some()
        && weights.contains(&format!("{DFLASH_PREFIX}.layers.0.self_attn.q_proj.weight"))
        && weights.contains(&format!("{DFLASH_PREFIX}.norm.weight"))
}

impl DFlashModule {
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        config: DFlashConfig,
        weights: &dyn WeightSource,
        device: Device,
        compute: DType,
        attn_w: DType,
        mlp_w: DType,
    ) -> Result<Self, ModelError> {
        let qlin = |key: &str, wq: DType| -> Result<QLinear, ModelError> {
            if let Some(q) = weights.quant(key, device) {
                return Ok(QLinear::Quant(q?));
            }
            let quantized = wq.is_quantized() && matches!(device, Device::Cuda(_));
            let load_dt = if quantized { DType::F16 } else { compute };
            let w = weights.tensor(key, device, load_dt)?;
            QLinear::build(w, if quantized { wq } else { compute }, compute)
        };
        let norm = |key: &str| -> Result<Tensor, ModelError> {
            weights.tensor(key, device, compute)
        };

        let conv = |p: &str| -> Result<Option<BlockConv>, ModelError> {
            if config.conv_taps == 0 {
                return Ok(None);
            }
            let groups = config.hidden_size / config.conv_group;
            Ok(Some(BlockConv {
                base: weights.tensor(&format!("{p}.base_kernel"), device, compute)?,
                proj: qlin(&format!("{p}.kernel_projection.weight"), compute)?,
                taps: config.conv_taps,
                groups,
                group: config.conv_group,
            }))
        };
        let (fc_key, fc_norm_key) = fc_names(weights).ok_or_else(|| ModelError::Load("dflash: нет проекции контекста".into()))?;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let p = format!("{DFLASH_PREFIX}.layers.{i}");
            layers.push(Layer {
                input_norm: norm(&format!("{p}.input_layernorm.weight"))?,
                post_attn_norm: norm(&format!("{p}.post_attention_layernorm.weight"))?,
                q_proj: qlin(&format!("{p}.self_attn.q_proj.weight"), attn_w)?,
                k_proj: qlin(&format!("{p}.self_attn.k_proj.weight"), attn_w)?,
                v_proj: qlin(&format!("{p}.self_attn.v_proj.weight"), attn_w)?,
                o_proj: qlin(&format!("{p}.self_attn.o_proj.weight"), attn_w)?,
                q_norm: norm(&format!("{p}.self_attn.q_norm.weight"))?,
                k_norm: norm(&format!("{p}.self_attn.k_norm.weight"))?,
                gate_proj: qlin(&format!("{p}.mlp.gate_proj.weight"), mlp_w)?,
                up_proj: qlin(&format!("{p}.mlp.up_proj.weight"), mlp_w)?,
                down_proj: qlin(&format!("{p}.mlp.down_proj.weight"), mlp_w)?,
                attn_conv: conv(&format!("{p}.attention_conv"))?,
                mlp_conv: conv(&format!("{p}.mlp_conv"))?,
            });
        }
        let selector = if config.selector_rank > 0 {
            let table = |key: &str| -> Result<Vec<u16>, ModelError> {
                let t = weights.tensor(key, Device::Cpu, DType::BF16)?;
                let v = t.flatten_all().and_then(|t| t.to_dtype(DType::F32)).and_then(|t| t.to_vec1::<f32>()).map_err(|e| ModelError::Load(e.to_string()))?;
                Ok(v.into_iter().map(|x| (x.to_bits() >> 16) as u16).collect())
            };
            Some(Selector {
                pred: table(&format!("{DFLASH_PREFIX}.candidate_selector.predecessor_codebook"))?,
                succ: table(&format!("{DFLASH_PREFIX}.candidate_selector.successor_codebook"))?,
                proj: qlin(&format!("{DFLASH_PREFIX}.candidate_selector.hidden_projection.weight"), compute)?,
                rank: config.selector_rank,
                top_k: config.selector_top_k,
            })
        } else {
            None
        };

        let rope_cap = config.max_position_embeddings;
        let rope = RopeCache::new(config.head_dim, rope_cap, config.rope_theta, device)
            .map_err(|e| ModelError::Build(format!("dflash rope: {e}")))?;

        Ok(Self {
            enc_fc: qlin(&fc_key, attn_w)?,
            enc_norm: norm(&fc_norm_key)?,
            selector,
            final_norm: norm(&format!("{DFLASH_PREFIX}.norm.weight"))?,
            config,
            layers,
            rope,
            device,
            compute,
        })
    }

    pub fn make_cache(&self) -> Result<DFlashCache, ModelError> {
        let c = &self.config;
        let cap = c.sliding_window + RING_SLACK + c.block_size;
        let nkv = c.num_key_value_heads;
        let hd = c.head_dim;
        let mut k = Vec::with_capacity(c.num_hidden_layers);
        let mut v = Vec::with_capacity(c.num_hidden_layers);
        for _ in 0..c.num_hidden_layers {
            k.push(
                Tensor::zeros(vec![1, nkv, cap, hd], self.compute, self.device)
                    .map_err(|e| ModelError::Build(e.to_string()))?,
            );
            v.push(
                Tensor::zeros(vec![1, nkv, cap, hd], self.compute, self.device)
                    .map_err(|e| ModelError::Build(e.to_string()))?,
            );
        }
        Ok(DFlashCache { k, v, len: 0, start: 0, cap })
    }

    /// Освободить место под `need` новых контекстных позиций + диффузионное
    /// окно: при переполнении оставляем хвост длиной `sliding_window`.
    fn roll_if_needed(&self, cache: &mut DFlashCache, need: usize) -> Result<(), ModelError> {
        let want = cache.len + need + self.config.block_size;
        if want <= cache.cap {
            return Ok(());
        }
        let keep = self.config.sliding_window.min(cache.len);
        let src = cache.len - keep;
        for l in 0..self.layers.len() {
            if keep > 0 {
                let tk = cache.k[l]
                    .narrow(2, src, keep)
                    .and_then(|t| t.contiguous())
                    .map_err(|e| ModelError::Forward(e.to_string()))?;
                let tv = cache.v[l]
                    .narrow(2, src, keep)
                    .and_then(|t| t.contiguous())
                    .map_err(|e| ModelError::Forward(e.to_string()))?;
                cache.k[l]
                    .kv_append_inplace(&tk, 0)
                    .map_err(|e| ModelError::Forward(e.to_string()))?;
                cache.v[l]
                    .kv_append_inplace(&tv, 0)
                    .map_err(|e| ModelError::Forward(e.to_string()))?;
            }
        }
        cache.start += src;
        cache.len = keep;
        Ok(())
    }

    fn heads(&self, x: &Tensor, s: usize, n: usize) -> Result<Tensor, ModelError> {
        x.reshape(vec![1, s, n, self.config.head_dim])
            .and_then(|t| t.permute(vec![0, 2, 1, 3]))
            .and_then(|t| t.contiguous())
            .map_err(|e| ModelError::Forward(e.to_string()))
    }

    /// Один draft-проход. `ctx_hidden` — выходы target-слоёв `target_layer_ids`
    /// для `m` принятых токенов, `ctx_pos` — абсолютная позиция первого из них,
    /// `anchor` — последний токен target'а (он же позиция `ctx_pos + m`).
    /// Возвращает финальные hidden позиций черновика `[draft_len, hidden]`.
    fn draft_hidden(
        &self,
        target: &DecoderModel,
        cache: &mut DFlashCache,
        ctx_hidden: &[Tensor],
        ctx_pos: usize,
        anchor: u32,
    ) -> Result<Tensor, ModelError> {
        let c = &self.config;
        let e = |r: Result<Tensor, SynaptixError>| r.map_err(|x| ModelError::Forward(x.to_string()));
        if ctx_hidden.len() != c.target_layer_ids.len() {
            return Err(ModelError::Shape(format!(
                "dflash: ожидалось {} tap-слоёв, получено {}",
                c.target_layer_ids.len(),
                ctx_hidden.len()
            )));
        }
        let m = ctx_hidden[0].dims()[1];
        if cache.start + cache.len != ctx_pos {
            return Err(ModelError::Shape(format!(
                "dflash: разрыв контекста — кэш до {}, новый блок с {ctx_pos}",
                cache.start + cache.len
            )));
        }
        // Блок контекста длиннее окна (первый ход длинного промпта: сюда
        // приходят tap-hidden'ы ВСЕГО промпта) режем по хвосту. Внимание
        // драфтера — band |i-j| < sliding_window, а контекстные K/V каждый слой
        // считает из выхода энкодера, а не из предыдущего слоя, поэтому
        // receptive field по слоям не растёт: всё, что дальше окна, на логиты
        // не влияет. Без обрезки блок физически не влезает в ring-кэш
        // (cap = sliding_window + RING_SLACK + block_size) и `kv_append` падает
        // с «seq_pos + t_new > max_seq».
        let (trimmed, ctx_hidden, ctx_pos, m) = if m > c.sliding_window {
            let keep = c.sliding_window;
            let cut: Vec<Tensor> = ctx_hidden
                .iter()
                .map(|t| e(t.narrow(1, m - keep, keep).and_then(|x| x.contiguous())))
                .collect::<Result<Vec<_>, _>>()?;
            // Отброшенный префикс старше окна — кэш начинается с нового хвоста.
            cache.start = ctx_pos + (m - keep);
            cache.len = 0;
            (Some(cut), ctx_hidden, ctx_pos + (m - keep), keep)
        } else {
            (None, ctx_hidden, ctx_pos, m)
        };
        let ctx_hidden: &[Tensor] = trimmed.as_deref().unwrap_or(ctx_hidden);
        self.roll_if_needed(cache, m)?;

        let refs: Vec<&Tensor> = ctx_hidden.iter().collect();
        let ctx = e(Tensor::cat(&refs, 2))?;
        if let Some(dir) = dump_dir() {
            let v = ctx.to_dtype(DType::F32).and_then(|x| x.flatten_all()).and_then(|x| x.to_vec1::<f32>()).map_err(|x| ModelError::Forward(x.to_string()))?;
            let raw: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            let _ = std::fs::write(format!("{dir}/ctx.f32"), raw);
            let _ = std::fs::write(format!("{dir}/meta.json"), format!(r#"{{"m": {m}, "ctx_pos": {ctx_pos}, "cache_len": {}, "anchor": {anchor}}}"#, cache.len));
        }
        let ctx = e(ctx.to_dtype(self.compute))?;
        let ctx = self.enc_fc.forward(&ctx)?;
        let ctx = e(rms_norm(&ctx, &self.enc_norm, c.rms_norm_eps))?;

        let bs = c.block_size;
        let mut ids = Vec::with_capacity(bs);
        ids.push(anchor);
        ids.resize(bs, c.mask_token_id);
        let ids_t = e(Tensor::from_vec(ids, vec![bs], self.device))?;
        // Драфтер эмбеддит БЕЗ RMS-нормы эмбеддинга (в отличие от target'а).
        let mut hidden = e(target
            .embed_rows(&ids_t)?
            .reshape(vec![1, bs, c.hidden_size]))?;
        hidden = e(hidden.to_dtype(self.compute))?;

        let (nh, nkv) = (c.num_attention_heads, c.num_key_value_heads);
        let scale = 1.0 / (c.head_dim as f32).sqrt();
        let block_pos = ctx_pos + m;

        for (li, layer) in self.layers.iter().enumerate() {
            let h = e(rms_norm(&hidden, &layer.input_norm, c.rms_norm_eps))?;
            let attn_coef = match &layer.attn_conv {
                Some(cv) => Some(e(cv.coefficients(&h))?),
                None => None,
            };
            let h = match (&layer.attn_conv, &attn_coef) {
                (Some(cv), Some(co)) => e(cv.apply(&h, co, 0))?,
                _ => h,
            };

            let q = self.heads(&layer.q_proj.forward(&h)?, bs, nh)?;
            let q = e(rms_norm(&q, &layer.q_norm, c.rms_norm_eps))?;
            let q = e(apply_rope_range(&q, &self.rope, block_pos, bs, RopeLayout::Split))?;

            if m > 0 {
                let kc = self.heads(&layer.k_proj.forward(&ctx)?, m, nkv)?;
                let kc = e(rms_norm(&kc, &layer.k_norm, c.rms_norm_eps))?;
                let kc = e(apply_rope_range(&kc, &self.rope, ctx_pos, m, RopeLayout::Split))?;
                let vc = self.heads(&layer.v_proj.forward(&ctx)?, m, nkv)?;
                cache.k[li]
                    .kv_append_inplace(&kc, cache.len)
                    .map_err(|x| ModelError::Forward(x.to_string()))?;
                cache.v[li]
                    .kv_append_inplace(&vc, cache.len)
                    .map_err(|x| ModelError::Forward(x.to_string()))?;
            }

            let kb = self.heads(&layer.k_proj.forward(&h)?, bs, nkv)?;
            let kb = e(rms_norm(&kb, &layer.k_norm, c.rms_norm_eps))?;
            let kb = e(apply_rope_range(&kb, &self.rope, block_pos, bs, RopeLayout::Split))?;
            let vb = self.heads(&layer.v_proj.forward(&h)?, bs, nkv)?;
            let ctx_end = cache.len + m;
            cache.k[li]
                .kv_append_inplace(&kb, ctx_end)
                .map_err(|x| ModelError::Forward(x.to_string()))?;
            cache.v[li]
                .kv_append_inplace(&vb, ctx_end)
                .map_err(|x| ModelError::Forward(x.to_string()))?;

            let total = ctx_end + bs;
            let k_all = e(cache.k[li].narrow(2, 0, total))?;
            let v_all = e(cache.v[li].narrow(2, 0, total))?;
            // Диффузионное окно смотрит двунаправленно (внутри блока) и на
            // контекст в пределах sliding-окна: band |i-j| < window, без causal.
            let win = (c.sliding_window - 1) as i32;
            let attn = match q.flash_attention_window(&k_all, &v_all, scale, win, false) {
                Ok(a) => a,
                Err(SynaptixError::Unsupported(_)) | Err(SynaptixError::NonContiguous) => {
                    let group = nh / nkv;
                    let kr = e(repeat_kv(&k_all, group))?;
                    let vr = e(repeat_kv(&v_all, group))?;
                    let mask = band_mask(bs, total, c.sliding_window, self.device, self.compute)?;
                    e(scaled_dot_attention(&q, &kr, &vr, scale, Some(&mask)))?
                }
                Err(x) => return Err(ModelError::Forward(x.to_string())),
            };
            let attn = e(attn
                .permute(vec![0, 2, 1, 3])
                .and_then(|t| t.contiguous())
                .and_then(|t| t.reshape(vec![1, bs, nh * c.head_dim])))?;
            let attn = layer.o_proj.forward(&attn)?;
            let attn = match (&layer.attn_conv, &attn_coef) {
                (Some(cv), Some(co)) => e(cv.apply(&attn, co, 1))?,
                _ => attn,
            };
            hidden = e(hidden.add(&attn))?;

            let h2 = e(rms_norm(&hidden, &layer.post_attn_norm, c.rms_norm_eps))?;
            let mlp_coef = match &layer.mlp_conv {
                Some(cv) => Some(e(cv.coefficients(&h2))?),
                None => None,
            };
            let h2 = match (&layer.mlp_conv, &mlp_coef) {
                (Some(cv), Some(co)) => e(cv.apply(&h2, co, 0))?,
                _ => h2,
            };
            let gate = e(layer.gate_proj.forward(&h2)?.silu())?;
            let up = layer.up_proj.forward(&h2)?;
            let mlp = layer.down_proj.forward(&e(gate.mul(&up))?)?;
            let mlp = match (&layer.mlp_conv, &mlp_coef) {
                (Some(cv), Some(co)) => e(cv.apply(&mlp, co, 1))?,
                _ => mlp,
            };
            hidden = e(hidden.add(&mlp))?;
        }
        cache.len += m;

        let hidden = e(rms_norm(&hidden, &self.final_norm, c.rms_norm_eps))?;
        // Позиция 0 блока — anchor (уже известен), кандидаты идут с позиции 1.
        e(hidden
            .narrow(1, 1, c.draft_len())
            .and_then(|t| t.contiguous())
            .and_then(|t| t.reshape(vec![c.draft_len(), c.hidden_size])))
    }

    /// Логиты кандидатов `[draft_len, vocab]` (DFlash без селектора).
    pub fn draft_logits(
        &self,
        target: &DecoderModel,
        cache: &mut DFlashCache,
        ctx_hidden: &[Tensor],
        ctx_pos: usize,
        anchor: u32,
    ) -> Result<Tensor, ModelError> {
        let cand = self.draft_hidden(target, cache, ctx_hidden, ctx_pos, anchor)?;
        target.lm_head_forward(&cand)
    }

    /// Черновик блока (greedy): у DFlash — argmax каждой позиции, у DFlash-2 —
    /// путь селектора по top-k сырых логитов головы target'а.
    pub fn draft_tokens(
        &self,
        target: &DecoderModel,
        cache: &mut DFlashCache,
        ctx_hidden: &[Tensor],
        ctx_pos: usize,
        anchor: u32,
    ) -> Result<Vec<u32>, ModelError> {
        let e = |r: Result<Tensor, SynaptixError>| r.map_err(|x| ModelError::Forward(x.to_string()));
        let cand = self.draft_hidden(target, cache, ctx_hidden, ctx_pos, anchor)?;
        let slots = self.config.draft_len();
        let host = |t: &Tensor| -> Result<Vec<f32>, ModelError> {
            t.to_dtype(DType::F32).and_then(|x| x.flatten_all()).and_then(|x| x.to_vec1::<f32>()).map_err(|x| ModelError::Forward(x.to_string()))
        };
        let Some(sel) = &self.selector else {
            // Argmax на хосте: по словарю 202k он быстрее общего редьюса карты.
            let v = host(&target.lm_head_forward(&cand)?)?;
            let vocab = v.len() / slots.max(1);
            return Ok((0..slots)
                .map(|r| v[r * vocab..(r + 1) * vocab].iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap_or(0))
                .collect());
        };
        let logits = e(target.lm_head_raw(&cand)?.to_dtype(DType::F32))?;
        // Top-k широких строк словаря — ядро сэмплера; значения — gather'ом.
        let vocab = logits.dims()[1];
        let valid = e(Tensor::from_vec(vec![vocab as u32; slots], vec![slots], logits.device()))?;
        let idx = e(logits.topk_wide(&valid, sel.top_k))?;
        let ids: Vec<u32> = idx
            .to_device(Device::Cpu)
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<u32>())
            .map_err(|x| ModelError::Forward(x.to_string()))?;
        if ids.iter().any(|&i| i as usize >= vocab) {
            return Err(ModelError::Forward("dflash: top-k кандидатов неполон".into()));
        }
        let k = sel.top_k;
        let flat_ids: Vec<u32> = ids.iter().enumerate().map(|(j, &i)| ((j / k) * vocab) as u32 + i).collect();
        let flat_ids = e(Tensor::from_vec(flat_ids, vec![slots * k], logits.device()))?;
        let unary = host(&e(logits.reshape(vec![slots * vocab]).and_then(|t| t.index_select(0, &flat_ids)))?)?;
        let hp = host(&sel.proj.forward(&cand)?)?;
        let path = sel.greedy_path(&ids, &unary, &hp, anchor, slots);
        if let Ok(dir) = std::env::var("SYN_DFLASH_DUMP") {
            let p = format!("{dir}/out.json");
            if !std::path::Path::new(&p).exists() {
                let cand_v = host(&cand)?;
                let raw: Vec<u8> = cand_v.iter().flat_map(|x| x.to_le_bytes()).collect();
                let _ = std::fs::write(format!("{dir}/cand.f32"), raw);
                let _ = std::fs::write(&p, format!(r#"{{"ids": {ids:?}, "unary": {unary:?}, "path": {path:?}}}"#));
            }
        }
        Ok(path)
    }
}

/// Отладка: каталог дампа первого шага драфтера (`SYN_DFLASH_DUMP`).
fn dump_dir() -> Option<String> {
    static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let d = std::env::var("SYN_DFLASH_DUMP").ok()?;
    (!ONCE.swap(true, std::sync::atomic::Ordering::SeqCst)).then_some(d)
}

fn repeat_kv(x: &Tensor, group: usize) -> Result<Tensor, SynaptixError> {
    if group == 1 {
        return Ok(x.clone());
    }
    let d = x.dims();
    let (b, nkv, s, hd) = (d[0], d[1], d[2], d[3]);
    let reps = Tensor::zeros(vec![b, nkv, group, s, hd], x.dtype(), x.device())?;
    x.unsqueeze(2)?
        .broadcast_add(&reps)?
        .reshape(vec![b, nkv * group, s, hd])
}

fn band_mask(
    tq: usize,
    tkv: usize,
    window: usize,
    device: Device,
    dtype: DType,
) -> Result<Tensor, ModelError> {
    let base = tkv - tq;
    let mut data = vec![0f32; tq * tkv];
    for i in 0..tq {
        let qi = (base + i) as i64;
        for j in 0..tkv {
            if (qi - j as i64).unsigned_abs() as usize >= window {
                data[i * tkv + j] = -1.0e4;
            }
        }
    }
    let m = Tensor::from_vec(data, vec![tq, tkv], device)
        .map_err(|e| ModelError::Forward(e.to_string()))?;
    m.to_dtype(dtype).map_err(|e| ModelError::Forward(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"{
        "architectures": ["MuseGlimmerAssistantModel"],
        "block_size": 16,
        "head_dim": 128,
        "hidden_size": 6656,
        "intermediate_size": 19968,
        "mask_token_id": 201818,
        "max_position_embeddings": 131072,
        "num_attention_heads": 32,
        "num_hidden_layers": 5,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-05,
        "sliding_window": 2048,
        "layer_types": ["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"],
        "target_layer_ids": [1, 13, 25, 37, 49],
        "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"}
    }"#;

    #[test]
    fn parses_config() {
        let c = DFlashConfig::from_hf_bytes(SAMPLE.as_bytes()).unwrap();
        assert_eq!(c.num_hidden_layers, 5);
        assert_eq!(c.num_key_value_heads, 8);
        assert_eq!(c.block_size, 16);
        assert_eq!(c.draft_len(), 15);
        assert_eq!(c.mask_token_id, 201_818);
        assert_eq!(c.target_layer_ids, vec![1, 13, 25, 37, 49]);
        assert_eq!(c.rope_theta, 500_000.0);
    }

    #[test]
    fn parses_dflash2_config() {
        let raw = r#"{"architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "hidden_size": 6656,
            "intermediate_size": 19968, "num_hidden_layers": 5, "num_attention_heads": 32, "num_key_value_heads": 8,
            "head_dim": 128, "rms_norm_eps": 1e-05, "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
            "max_position_embeddings": 1048576, "sliding_window": 2048,
            "dflash_config": {"block_size": 16, "mask_token_id": 201818, "target_layer_ids": [1, 13, 25, 37, 49],
                "conv_kernel_size": 2, "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 16},
            "layer_types": ["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"]}"#;
        let c = DFlashConfig::from_hf_bytes(raw.as_bytes()).unwrap();
        assert_eq!((c.block_size, c.mask_token_id, c.draft_len()), (16, 201_818, 15));
        assert_eq!(c.target_layer_ids, vec![1, 13, 25, 37, 49]);
        assert_eq!((c.conv_taps, c.conv_group), (2, 16));
        assert_eq!((c.selector_rank, c.selector_top_k), (256, 16));
    }

    #[test]
    fn selector_walks_transitions() {
        // Ранг 1, 2 кандидата на позицию, словарь из 4 токенов: переход из
        // токена 1 сильно тянет к токену 3, хотя унарно лучше токен 2.
        let bf = |x: f32| (x.to_bits() >> 16) as u16;
        let sel = Selector {
            pred: [0.0, 1.0, 0.0, 0.0].map(bf).to_vec(),
            succ: [0.0, 0.0, 0.0, 1.0].map(bf).to_vec(),
            proj: QLinear::Dense(synaptix_nn::linear::Linear::new(Tensor::zeros(vec![1, 1], DType::F32, Device::Cpu).unwrap(), None).unwrap()),
            rank: 1,
            top_k: 2,
        };
        let ids = [0u32, 1, 2, 3];
        let unary = [0.0f32, 1.0, 1.0, 0.5];
        let hp = [1.0f32, 5.0];
        assert_eq!(sel.greedy_path(&ids, &unary, &hp, 0, 2), vec![1, 3]);
    }

    #[test]
    fn band_mask_is_bidirectional() {
        let m = band_mask(4, 10, 3, Device::Cpu, DType::F32).unwrap();
        let v = m.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        // q-строка 0 = абсолютная позиция 6 (base = 10-4)
        assert_eq!(v[6], 0.0, "своя позиция видна");
        assert_eq!(v[8], 0.0, "позиция впереди в пределах окна видна (bidirectional)");
        assert_eq!(v[3], -1.0e4, "за пределами окна — маска");
        assert_eq!(v[4], 0.0, "|6-4| = 2 < 3 — видно");
    }
}
