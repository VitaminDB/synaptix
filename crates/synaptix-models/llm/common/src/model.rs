use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::error::Result as CoreResult;
use synaptix_core::error::SynaptixError;
use synaptix_core::tensor::quant::QuantWeight;
use synaptix_core::tensor::Tensor;
use synaptix_ops::attention::linear::{
    gated_delta_decay_beta, gated_delta_net_recurrent, GatedDeltaNetState,
};
use synaptix_ops::attention::softmax::scaled_dot_attention;
use synaptix_ops::conv::causal_conv1d::causal_conv1d_stateful;
use synaptix_ops::embed::token_embedding;
use synaptix_ops::norm::rms_norm::rms_norm;
use synaptix_ops::pos::rope::{apply_rope_range, apply_rope_with_cossin, RopeLayout};

/// Откуда брать позиции RoPE для прогона блоков.
///
/// Обычный текст — [`Self::Sequential`]: позиция токена равна его индексу в
/// последовательности (`past + i`). Мультимодальный промпт Qwen-VL /
/// Qwen3.5 живёт на M-RoPE: у патчей картинки три оси позиций (время,
/// строка, столбец), а текст после блока продолжается не с `h·w`, а с
/// `max(h, w)`. Такие таблицы cos/sin строятся снаружи на весь промпт
/// ([`Self::Tables`]), а декод после него идёт по 1D-позициям со сдвигом
/// ([`Self::Shifted`]: `past + i + delta`, где `delta = max_pos + 1 − L`).
#[derive(Clone, Copy)]
pub enum RopePositions<'a> {
    Sequential,
    Shifted(i64),
    /// `[L, rotary_dim/2]` F32 на весь промпт; берутся строки `[past, past+s)`.
    Tables { cos: &'a Tensor, sin: &'a Tensor },
}
use synaptix_ops::pos::rope_cache::RopeCache;

use crate::config::{Activation, DecoderConfig, LayerKind, NormGain};
use crate::weights::{QLinear, WeightSource};

const MASK_NEG: f32 = -1.0e4;

static PREFILL_PROF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Включить/выключить per-op prefill-профиль (аналог [`set_decode_prof`], для
/// prefill-пути). Дефолт ВЫКЛ; перф-инструмент для examples/бенчей.
pub fn set_prefill_prof(on: bool) {
    PREFILL_PROF.store(on, std::sync::atomic::Ordering::Relaxed);
}

fn prefill_prof_on() -> bool {
    PREFILL_PROF.load(std::sync::atomic::Ordering::Relaxed)
}

thread_local! {
    static PROF_ACC: std::cell::RefCell<std::collections::BTreeMap<&'static str, (f64, u64)>> =
        std::cell::RefCell::new(std::collections::BTreeMap::new());
    static DECODE_PROF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Включить/выключить per-op decode-профиль (аналог [`prefill_prof_on`], но для
/// `forward_decode_dev`-пути). ОБЯЗАН быть ВЫКЛ во время CUDA-graph capture:
/// `prof` синхронизирует stream, а sync под capture нелегален.
pub fn set_decode_prof(on: bool) {
    DECODE_PROF.with(|c| c.set(on));
}

#[inline]
fn quant_on_load(device: Device) -> bool {
    matches!(device, Device::Cuda(_) | Device::Cpu)
}

fn prof_on() -> bool {
    prefill_prof_on() || DECODE_PROF.with(|c| c.get())
}

#[inline]
fn prof<T>(device: Device, name: &'static str, f: impl FnOnce() -> T) -> T {
    // Под захватом графа синхронизация запрещена: она рушит захват, и упавший
    // захват оставлял поток службы непригодным для всех моделей.
    if !prof_on() || synaptix_core::device::cuda::graph_capturing() {
        return f();
    }
    if device.is_cuda() {
        let _ = synaptix_core::device::cuda::synchronize(device.ordinal());
    }
    let t0 = std::time::Instant::now();
    let r = f();
    if device.is_cuda() {
        let _ = synaptix_core::device::cuda::synchronize(device.ordinal());
    }
    let dt = t0.elapsed().as_secs_f64() * 1000.0;
    PROF_ACC.with(|m| {
        let mut m = m.borrow_mut();
        let e = m.entry(name).or_insert((0.0, 0));
        e.0 += dt;
        e.1 += 1;
    });
    r
}

fn prof_report_and_clear(phase: &str) -> String {
    PROF_ACC.with(|m| {
        let mut m = m.borrow_mut();
        let mut lines: Vec<(&'static str, f64, u64)> =
            m.iter().map(|(k, (t, c))| (*k, *t, *c)).collect();
        lines.sort_by(|a, b| b.1.total_cmp(&a.1));
        let total: f64 = lines.iter().map(|x| x.1).sum();
        let mut s = format!("\n=== {phase} phase breakdown (synced total {total:.1} ms) ===\n");
        for (k, t, c) in lines {
            let pct = if total > 0.0 { 100.0 * t / total } else { 0.0 };
            let per = if c > 0 { t / c as f64 } else { 0.0 };
            s += &format!("  {k:24} {t:9.3} ms  {pct:5.1}%  ({c} calls, {per:.4} ms/call)\n");
        }
        m.clear();
        s
    })
}

pub fn prefill_prof_report_and_clear() -> String {
    prof_report_and_clear("prefill")
}

pub fn decode_prof_report_and_clear() -> String {
    prof_report_and_clear("decode")
}

/// Режим резидент/offload для [`DecoderModel::build_auto`].
/// `Auto` (default) — резидент с откатом в offload при OOM;
/// `Resident` — всегда GPU-резидент; `Offload` — всегда host-stream.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum OffloadMode {
    #[default]
    Auto,
    Resident,
    Offload,
}

static OFFLOAD_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

pub fn set_offload_mode(mode: OffloadMode) {
    let v = match mode {
        OffloadMode::Auto => 0,
        OffloadMode::Resident => 1,
        OffloadMode::Offload => 2,
    };
    OFFLOAD_MODE.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// Стопки экспертов модели в бандле (`None` — источник не квантованный
/// бандл или у слоёв нет квантованных стопок): MoE-слои Qwen-MoE —
/// `model.layers.N.mlp`, ветка экспертов Gemma-4 — `model.layers.N`, в
/// именах источника ([`WeightSource::source_key`]).
fn expert_stacks_for(cfg: &DecoderConfig, weights: &dyn WeightSource) -> Option<std::sync::Arc<crate::expert_mirror::ExpertStacks>> {
    let loader = weights.bundle_loader()?;
    let prefixes = (0..cfg.num_hidden_layers).map(|l| {
        if cfg.moe_ffn_at(l).is_some() {
            Some(weights.source_key(&format!("model.layers.{l}.mlp")))
        } else if cfg.moe_branch().is_some() {
            Some(weights.source_key(&format!("model.layers.{l}")))
        } else {
            None
        }
    });
    let stacks = std::sync::Arc::new(crate::expert_mirror::ExpertStacks::from_prefixes(loader, prefixes));
    (0..cfg.num_hidden_layers).any(|l| crate::expert_mirror::has_lazy_stacks(&*stacks, l)).then_some(stacks)
}

/// Зонд раскладки экспертов модели: слои со стопками в бандле, экспертов на
/// слой и их байты. Изначально эксперты на карте; при оффлоаде кэш и зеркало
/// сообщаются через [`crate::placement::LivePlacement`].
fn expert_placement_probe(cfg: &DecoderConfig, weights: &dyn WeightSource, device: Device) -> Option<crate::placement::PlacementProbe> {
    let stacks = expert_stacks_for(cfg, weights)?;
    let layers = (0..cfg.num_hidden_layers).filter(|l| crate::expert_mirror::has_lazy_stacks(&*stacks, *l)).count();
    let per = (0..cfg.num_hidden_layers)
        .find_map(|l| cfg.moe_ffn_at(l).map(|m| m.num_experts))
        .or_else(|| cfg.moe_branch().map(|m| m.num_experts))?;
    (layers > 0 && per > 0).then(|| crate::placement::PlacementProbe {
        layers: layers as u32,
        experts_per_layer: per as u32,
        total_bytes: stacks.total_bytes(device),
        cache: None,
        zc_pool: None,
        mirror_budget: None,
        live: Some(std::sync::Arc::default()),
    })
}

/// Хвостовые блоки, которым не хватило видеопамяти, держать в закреплённой
/// RAM и читать ядрами прямо оттуда (zero-copy), а не возить по одному на
/// каждом проходе. Так по умолчанию: адреса весов постоянны, CUDA-графы
/// декода остаются включёнными, а ответ токен в токен тот же, что у модели
/// целиком на карте (Qwen3.8-27B, 20 блоков в RAM: 6.5 ток/с против 3.1 у
/// стрима). `SYN_TAIL=stream` — прежний стрим блоков.
/// До скольких токенов проход читает хвост из закреплённой RAM напрямую, без
/// стрима блоков: декод, сверка MTP и досчёт хвоста промпта после точки
/// возврата (до 63 токенов). План видеопамяти фасада считает такой ход
/// «прямым» по этой же границе — запаса под въезжающие блоки ему не нужно.
pub const TAIL_DIRECT_MAX: usize = 256;

pub fn tail_mapped() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !matches!(std::env::var("SYN_TAIL").as_deref(), Ok("stream")))
}

pub fn offload_mode() -> OffloadMode {
    // `SYN_OFFLOAD=resident|offload|auto` — принудительно, поверх настройки
    // процесса (отладка и замеры).
    if let Ok(v) = std::env::var("SYN_OFFLOAD") {
        match v.to_ascii_lowercase().as_str() {
            "resident" | "1" => return OffloadMode::Resident,
            "offload" | "2" => return OffloadMode::Offload,
            "auto" | "0" => return OffloadMode::Auto,
            _ => {}
        }
    }
    match OFFLOAD_MODE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => OffloadMode::Resident,
        2 => OffloadMode::Offload,
        _ => OffloadMode::Auto,
    }
}

/// Эвристика «ошибка = нехватка VRAM» для авто-отката резидент→offload
/// (`build_auto`). CUDA-аллокаторы рапортуют OOM по-разному (alloc_zeros/
/// out of memory / OOM) — матчим по подстроке.
fn is_oom_err(e: &ModelError) -> bool {
    let s = e.to_string().to_ascii_lowercase();
    s.contains("oom")
        || s.contains("out of memory")
        || s.contains("outofmemory")
        || s.contains("alloc_zeros")
        || s.contains("alloc failed")
}

pub struct FullAttn {
    q_proj: QLinear,
    k_proj: QLinear,
    /// `None` — слой берёт значения из проекции K (`attention_k_eq_v` у
    /// Gemma-4): своей матрицы V в чекпойнте нет.
    v_proj: Option<QLinear>,
    o_proj: QLinear,
    /// Смещения проекций q/k/v (`attention_bias`, Qwen2/2.5): `[N]` в compute.
    q_bias: Option<Tensor>,
    k_bias: Option<Tensor>,
    v_bias: Option<Tensor>,
    q_norm: Option<Tensor>,
    k_norm: Option<Tensor>,
    /// RMS-норма поверх V без обучаемого веса (Gemma-4). Хранится вектором
    /// единиц, чтобы путь совпал с обычной head-нормой.
    v_norm: Option<Tensor>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    attn_output_gate: bool,
    attn_scale: f32,
    rms_eps: f32,
    use_flash: bool,
    sliding_window: Option<usize>,
    kv_shared: bool,
    /// Sigmoid-гейт на голову (LFM3 `gate_proj`: `[heads, hidden]`).
    head_gate: Option<QLinear>,
}

pub struct LinearAttn {
    in_proj_qkv: QLinear,
    in_proj_a: QLinear,
    in_proj_b: QLinear,
    in_proj_z: QLinear,
    out_proj: QLinear,
    conv_w: Vec<f32>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    norm_weight: Tensor,
    num_k_heads: usize,
    num_v_heads: usize,
    dk: usize,
    dv: usize,
    conv_k: usize,
    key_dim: usize,
    value_dim: usize,
    conv_dim: usize,
    q_scale: f32,
    rms_eps: f32,
    conv_w_dev: Option<Tensor>,
    a_log_dev: Option<Tensor>,
    dt_bias_dev: Option<Tensor>,
    norm_w_f16: Option<Tensor>,
}

pub enum Mixer {
    Full(FullAttn),
    Linear(LinearAttn),
    Conv(ShortConv),
}

/// Короткая каузальная свёртка LFM (`Lfm2/3ShortConv`): `in_proj` → B, C, x
/// (по трети каналов), `y = C · conv_k(B · x)` (depthwise, каузальная, без смещения),
/// `out_proj`. Состояние — последние `k − 1` входов свёртки ([`ConvState`]).
pub struct ShortConv {
    in_proj: QLinear,
    out_proj: QLinear,
    /// Отводы свёртки: `k` тензоров `[1, 1, H]` (вес отвода j — для входа t − (k−1) + j).
    taps: Vec<Tensor>,
    /// Все отводы одним тензором `[1, k, H]` — шаг декода одной операцией.
    taps_all: Tensor,
    /// Отводы на хосте `[k, H]` (F32) — слитая свёртка на CPU.
    taps_host: std::sync::Arc<Vec<f32>>,
    k: usize,
    hidden: usize,
}

/// Состояние короткой свёртки: последние `k − 1` входов `[B, k−1, H]`.
pub struct ConvState {
    pub state: Tensor,
}

pub struct Mlp {
    gate_proj: QLinear,
    up_proj: QLinear,
    down_proj: QLinear,
    activation: Activation,
    /// Путь блока в источнике весов (`….mlp`) — ключи калибровки (`calib::record`).
    calib_prefix: std::sync::Arc<str>,
}

/// FFN блока: плотный MLP либо разрежённый Qwen-MoE вместо него (роутер,
/// top-k экспертов, shared-эксперт — см. [`crate::config::MoeFfnSpec`]).
pub enum Ffn {
    Dense(Mlp),
    Moe(crate::moe::MoeFfn),
}

impl Ffn {
    /// Плотный MLP, если FFN плотный (слитые пути декода знают только его).
    pub fn dense(&self) -> Option<&Mlp> {
        match self {
            Ffn::Dense(m) => Some(m),
            Ffn::Moe(_) => None,
        }
    }

    /// MoE-слой, если FFN — MoE.
    pub fn moe(&self) -> Option<&crate::moe::MoeFfn> {
        match self {
            Ffn::Moe(m) => Some(m),
            Ffn::Dense(_) => None,
        }
    }

    fn bytes(&self) -> usize {
        match self {
            Ffn::Dense(m) => m.bytes(),
            Ffn::Moe(m) => m.bytes(),
        }
    }

    fn to_device(&self, dev: Device) -> Result<Self, ModelError> {
        match self {
            Ffn::Dense(m) => Ok(Ffn::Dense(m.to_device(dev)?)),
            Ffn::Moe(_) => Err(ModelError::Build(
                "host-stream блоков не поддержан для слоёв с экспертами".into(),
            )),
        }
    }

    /// Выход FFN на входе `[B, S, H]`. Эксперты: один токен при готовом
    /// device-пути — роутер и выбор экспертов на карте (без выгрузки логитов
    /// на хост, это и есть основная цена шага декода MoE), иначе обычный
    /// путь через хостовый роутер.
    fn forward(&self, h: &Tensor) -> Result<Tensor, ModelError> {
        match self {
            Ffn::Dense(m) => m.forward(h),
            Ffn::Moe(m) if m.dev_path_ready() && h.dims().iter().product::<usize>() == m.config().hidden_size => {
                self.forward_decode(h)
            }
            Ffn::Moe(m) => {
                let dims = h.dims().to_vec();
                let hs = dims[dims.len() - 1];
                let rows: usize = dims[..dims.len() - 1].iter().product();
                let flat = h.reshape(vec![rows, hs]).and_then(|x| x.contiguous()).coerr()?;
                let out = m.forward(&flat)?;
                out.reshape(dims).coerr()
            }
        }
    }

    /// Шаг декода одного токена: эксперты считаются device-путём (без
    /// синхронизаций — под захват CUDA-графа), если он готов.
    fn forward_decode(&self, h: &Tensor) -> Result<Tensor, ModelError> {
        match self {
            Ffn::Moe(m) if m.dev_path_ready() && h.dims().iter().product::<usize>() == m.config().hidden_size => {
                let hs = m.config().hidden_size;
                let flat = h.reshape(vec![1usize, hs]).and_then(|x| x.contiguous()).coerr()?;
                m.forward_dev(&flat, None)?.reshape(h.dims().to_vec()).coerr()
            }
            _ => self.forward(h),
        }
    }
}

/// MoE-ветка блока: считается ПАРАЛЛЕЛЬНО плотному MLP от одного и того же
/// входа, выходы складываются под общей пост-нормой (Gemma-4, где плотный MLP
/// играет роль всегда активного эксперта).
pub struct MoeSide {
    /// Вес RMS-нормы входа роутера. В HF норма роутера без веса, а результат
    /// домножается на `router.scale · hidden^-1/2`; множитель свёрнут сюда.
    router_norm: Tensor,
    /// `pre_feedforward_layernorm_2` — вход экспертов.
    pre_norm: Tensor,
    /// `post_feedforward_layernorm_1` — поверх выхода плотного MLP.
    post_dense: Tensor,
    /// `post_feedforward_layernorm_2` — поверх выхода MoE.
    post_moe: Tensor,
    ffn: crate::moe::MoeFfn,
}

pub struct Block {
    pre_attn_norm: Tensor,
    post_attn_norm: Option<Tensor>,
    pre_mlp_norm: Tensor,
    post_mlp_norm: Option<Tensor>,
    mixer: Mixer,
    mlp: Ffn,
    moe: Option<MoeSide>,
    layer_scalar: Option<f32>,
    ple: Option<BlockPle>,
    rms_eps: f32,
    post_eps: f32,
}

pub struct BlockPle {
    gate: QLinear,
    proj: QLinear,
    post_norm: Tensor,
}

/// Deepstack медиа на префилл: см. [`DecoderModel::set_deepstack`].
#[derive(Clone)]
pub struct Deepstack {
    /// Абсолютные позиции заполнителей в KV, по возрастанию.
    pub positions: Vec<usize>,
    /// По тензору `[positions.len(), hidden]` на каждый из первых блоков.
    pub rows: Vec<Tensor>,
}

pub struct ModelPle {
    rows: std::sync::Arc<dyn crate::weights::RowSource>,
    model_proj: QLinear,
    proj_norm: Tensor,
    dim: usize,
    layers: usize,
}

impl FullAttn {
    fn to_device(&self, dev: Device) -> Result<Self, ModelError> {
        let t = |x: &Tensor| x.to_device(dev).map_err(|e| ModelError::Load(e.to_string()));
        let ot = |x: &Option<Tensor>| -> Result<Option<Tensor>, ModelError> {
            Ok(match x { Some(v) => Some(t(v)?), None => None })
        };
        Ok(Self {
            q_proj: self.q_proj.to_device(dev)?,
            k_proj: self.k_proj.to_device(dev)?,
            v_proj: match &self.v_proj {
                Some(p) => Some(p.to_device(dev)?),
                None => None,
            },
            o_proj: self.o_proj.to_device(dev)?,
            head_gate: match &self.head_gate {
                Some(p) => Some(p.to_device(dev)?),
                None => None,
            },
            q_norm: ot(&self.q_norm)?,
            k_norm: ot(&self.k_norm)?,
            v_norm: ot(&self.v_norm)?,
            q_bias: ot(&self.q_bias)?,
            k_bias: ot(&self.k_bias)?,
            v_bias: ot(&self.v_bias)?,
            num_heads: self.num_heads,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            rotary_dim: self.rotary_dim,
            attn_output_gate: self.attn_output_gate,
            attn_scale: self.attn_scale,
            rms_eps: self.rms_eps,
            use_flash: self.use_flash,
            sliding_window: self.sliding_window,
            kv_shared: self.kv_shared,
        })
    }
}

impl Mlp {
    fn to_device(&self, dev: Device) -> Result<Self, ModelError> {
        Ok(Self {
            gate_proj: self.gate_proj.to_device(dev)?,
            up_proj: self.up_proj.to_device(dev)?,
            down_proj: self.down_proj.to_device(dev)?,
            activation: self.activation,
            calib_prefix: self.calib_prefix.clone(),
        })
    }
}

impl LinearAttn {
    /// Перенос на устройство (host-stream Hybrid-блоков: CPU-резидент → GPU по
    /// требованию). Device-зеркала (conv_w_dev/a_log_dev/dt_bias_dev/norm_w_f16)
    /// пересоздаются из host-векторов на целевом устройстве (как в `build_ext`),
    /// чтобы CUDA-пути decode/prefill (требуют conv_w_dev) работали и на
    /// стриминговом блоке. На CPU зеркала = None.
    fn to_device(&self, dev: Device) -> Result<Self, ModelError> {
        let norm_weight = self.norm_weight.to_device(dev).map_err(|e| ModelError::Load(e.to_string()))?;
        let dev_dt = if self.norm_weight.dtype() == DType::BF16 { DType::BF16 } else { DType::F16 };
        let (conv_w_dev, a_log_dev, dt_bias_dev, norm_w_f16) = if dev.is_cpu() {
            (None, None, None, None)
        } else {
            let mk = |v: &Vec<f32>, shape: Vec<usize>| -> Result<Tensor, ModelError> {
                Tensor::from_vec(v.clone(), shape, dev).map_err(|e| ModelError::Load(e.to_string()))
            };
            (
                Some(
                    mk(&self.conv_w, vec![self.conv_dim, self.conv_k])?
                        .to_dtype(dev_dt)
                        .map_err(|e| ModelError::Load(e.to_string()))?,
                ),
                Some(mk(&self.a_log, vec![self.num_v_heads])?),
                Some(mk(&self.dt_bias, vec![self.num_v_heads])?),
                Some(
                    norm_weight
                        .to_dtype(dev_dt)
                        .map_err(|e| ModelError::Load(e.to_string()))?,
                ),
            )
        };
        Ok(Self {
            in_proj_qkv: self.in_proj_qkv.to_device(dev)?,
            in_proj_a: self.in_proj_a.to_device(dev)?,
            in_proj_b: self.in_proj_b.to_device(dev)?,
            in_proj_z: self.in_proj_z.to_device(dev)?,
            out_proj: self.out_proj.to_device(dev)?,
            conv_w: self.conv_w.clone(),
            a_log: self.a_log.clone(),
            dt_bias: self.dt_bias.clone(),
            norm_weight,
            num_k_heads: self.num_k_heads,
            num_v_heads: self.num_v_heads,
            dk: self.dk,
            dv: self.dv,
            conv_k: self.conv_k,
            key_dim: self.key_dim,
            value_dim: self.value_dim,
            conv_dim: self.conv_dim,
            q_scale: self.q_scale,
            rms_eps: self.rms_eps,
            conv_w_dev,
            a_log_dev,
            dt_bias_dev,
            norm_w_f16,
        })
    }
}

impl FullAttn {
    /// Вес слоя в байтах — для планирования частичного оффлоада.
    fn bytes(&self) -> usize {
        self.q_proj.bytes()
            + self.k_proj.bytes()
            + self.v_proj.as_ref().map_or(0, |p| p.bytes())
            + self.o_proj.bytes()
            + tensor_bytes(self.q_norm.as_ref())
            + tensor_bytes(self.k_norm.as_ref())
    }
}

impl LinearAttn {
    /// Формат квант-активации для слитого декода: все четыре входные проекции
    /// одного квант-формата (MXFP8|NVFP4) — один групповой GEMV, device-зеркала
    /// состояния и F16-норма на месте, `out_proj` квантован.
    fn fused_fmt(&self) -> Option<DType> {
        let fmt = self.in_proj_qkv.quant_dtype()?;
        if !matches!(fmt, DType::MXFP8 | DType::NVFP4) {
            return None;
        }
        let same = [&self.in_proj_z, &self.in_proj_a, &self.in_proj_b]
            .iter()
            .all(|l| l.quant_dtype() == Some(fmt));
        let mirrors = self.conv_w_dev.is_some() && self.a_log_dev.is_some() && self.dt_bias_dev.is_some() && self.norm_w_f16.is_some();
        (same && mirrors && self.out_proj.quant_dtype().is_some() && self.num_v_heads % 16 == 0).then_some(fmt)
    }

    fn bytes(&self) -> usize {
        self.in_proj_qkv.bytes()
            + self.in_proj_a.bytes()
            + self.in_proj_b.bytes()
            + self.in_proj_z.bytes()
            + self.out_proj.bytes()
            + tensor_bytes(Some(&self.norm_weight))
            + tensor_bytes(self.conv_w_dev.as_ref())
            + tensor_bytes(self.a_log_dev.as_ref())
            + tensor_bytes(self.dt_bias_dev.as_ref())
            + tensor_bytes(self.norm_w_f16.as_ref())
    }
}

impl Mlp {
    fn bytes(&self) -> usize {
        self.gate_proj.bytes() + self.up_proj.bytes() + self.down_proj.bytes()
    }
}

impl Block {
    /// Сколько памяти занимает блок целиком. По нему планируется частичный
    /// оффлоад: сколько блоков оставить на карте, чтобы под контекст осталось
    /// нужное количество памяти.
    pub fn bytes(&self) -> usize {
        let mixer = match &self.mixer {
            Mixer::Full(fa) => fa.bytes(),
            Mixer::Linear(la) => la.bytes(),
            Mixer::Conv(sc) => sc.bytes(),
        };
        mixer
            + self.mlp.bytes()
            + self.moe.as_ref().map_or(0, |m| m.ffn.bytes())
            + tensor_bytes(Some(&self.pre_attn_norm))
            + tensor_bytes(self.post_attn_norm.as_ref())
            + tensor_bytes(Some(&self.pre_mlp_norm))
            + tensor_bytes(self.post_mlp_norm.as_ref())
    }

    /// Блок лежит на этом устройстве (по первому весу — они переезжают вместе).
    fn on_device(&self, dev: Device) -> bool {
        self.pre_attn_norm.device() == dev
    }

    /// Перенос блока на устройство (host-stream: CPU-резидент → GPU по
    /// требованию). Linear-mixer не поддержан (gemma/llama full-attention only).
    fn to_device(&self, dev: Device) -> Result<Self, ModelError> {
        let t = |x: &Tensor| x.to_device(dev).map_err(|e| ModelError::Load(e.to_string()));
        let ot = |x: &Option<Tensor>| -> Result<Option<Tensor>, ModelError> {
            Ok(match x { Some(v) => Some(t(v)?), None => None })
        };
        if self.moe.is_some() {
            return Err(ModelError::Build(
                "host-stream блоков не поддержан для слоёв с MoE-веткой".into(),
            ));
        }
        let mixer = match &self.mixer {
            Mixer::Full(fa) => Mixer::Full(fa.to_device(dev)?),
            Mixer::Linear(la) => Mixer::Linear(la.to_device(dev)?),
            Mixer::Conv(sc) => Mixer::Conv(sc.to_device(dev)?),
        };
        Ok(Self {
            pre_attn_norm: t(&self.pre_attn_norm)?,
            post_attn_norm: ot(&self.post_attn_norm)?,
            pre_mlp_norm: t(&self.pre_mlp_norm)?,
            post_mlp_norm: ot(&self.post_mlp_norm)?,
            mixer,
            mlp: self.mlp.to_device(dev)?,
            moe: None,
            layer_scalar: self.layer_scalar,
            ple: match &self.ple {
                Some(p) => Some(BlockPle { gate: p.gate.to_device(dev)?, proj: p.proj.to_device(dev)?, post_norm: t(&p.post_norm)? }),
                None => None,
            },
            rms_eps: self.rms_eps,
            post_eps: self.post_eps,
        })
    }
}

pub struct DecoderModel {
    /// Закреплённое зеркало стопок экспертов в RAM (оффлоад из бандла):
    /// живёт, пока жива модель ([`crate::expert_mirror::host_mirror`]).
    /// ПЕРВОЕ поле: поля роняются по порядку, и копировщики зеркала должны
    /// встать раньше, чем блоки отпустят mmap бандла, из которого они читают
    /// (иначе выгрузка модели при недокопированном зеркале — SIGSEGV: служба
    /// падала на Drama 3, 27.11.2026).
    host_mirror: Option<synaptix_core::device::cuda::OffloadPinCacheGuard>,
    pub config: DecoderConfig,
    pub device: Device,
    pub dtype: DType,
    pub kv_dtype: DType,
    embed: Option<Tensor>,
    embed_q: Option<QuantWeight>,
    /// Обратный поворот Адамара после gather из квантованного `embed_tokens`
    /// (`prism_hadamard.json` у тернарных моделей PrismML Bonsai).
    embed_hadamard: Option<(usize, Option<Tensor>)>,
    /// Таблица эмбеддингов в RAM (оффлоад блоков, т.е. модель не влезла):
    /// строки токенов выбираются на хосте и едут на карту — на декоде это
    /// одна строка, а VRAM освобождается на всю таблицу (у 248k×5120 — 1.3 ГБ
    /// в MXFP8, 2.5 ГБ плотно). `embed` и `embed_q` тогда пусты.
    embed_host: Option<Tensor>,
    embed_norm: Option<Tensor>,
    final_norm: Tensor,
    lm_head: QLinear,
    blocks: Vec<Block>,
    rope_global: RopeCache,
    rope_local: Option<RopeCache>,
    rope_capacity: usize,
    embed_scale: Option<f32>,
    /// Блоки CPU-резидентны и стримятся на GPU per-block в forward (pinned-H2D
    /// с префетчем) — bf16-энкодер 24GB на 24GB-карте. Декод-петли не поддержаны.
    /// Сколько первых блоков живут на устройстве. Остальные — на хосте и
    /// стримятся по одному во время forward'а с префетчем следующего.
    /// Равно числу блоков — вся модель резидентна (обычный путь).
    resident_blocks: usize,
    /// Блоки, чьи веса лежат в закреплённой RAM и читаются ядрами прямо
    /// оттуда (zero-copy, см. [`tail_mapped`]): для forward'а они «на карте»
    /// — адреса постоянны, графы годны, — но видеопамяти не занимают.
    mapped: Vec<bool>,
    /// Таблица эмбеддингов лежит в закреплённой RAM (см. `map_embeddings`).
    embed_mapped: bool,
    /// Копия `resident_blocks` для виджетов службы (читается без замка).
    resident_live: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// Уникальный номер экземпляра модели и поколение её весов (растёт при
    /// переносе блоков) — ключ годности захваченных графов.
    instance_id: u64,
    weights_gen: u64,
    /// Адаптеры LoRA при генерации ([`lora`]).
    lora: lora::LoraState,
    /// Поколение набора адаптеров (растёт при каждой смене).
    lora_gen: u64,
    /// MoE, не влезшая на карту: эксперты живут в RAM, на карту едут
    /// выбранные роутером — через этот общий кэш. Блоки (внимание, плотный
    /// MLP, роутеры) при этом резидентны. Ёмкость подгоняется под фазу
    /// ([`Self::fit_expert_cache`]).
    expert_cache: Option<std::sync::Arc<crate::moe::ExpertCache>>,
    /// Раскладка экспертов для виджетов службы (`None` — модель без стопок
    /// экспертов в бандле).
    placement: Option<crate::placement::PlacementProbe>,
    ple: Option<ModelPle>,
    ple_cur: std::sync::Mutex<Option<Tensor>>,
    /// Deepstack медиа (MOSS-Audio, Qwen3-VL): строки, которые прибавляются к
    /// выходу первых блоков на позициях заполнителей — ставит пайплайн на
    /// время префилла (см. [`Self::set_deepstack`]).
    deepstack: std::sync::Mutex<Option<Deepstack>>,
}

pub struct KvCacheLayer {
    pub k: Tensor,
    pub v: Tensor,
    pub k_scale: Option<Tensor>,
    pub v_scale: Option<Tensor>,
    pub start: usize,
    /// Окно sliding-слоя, запомненное при повороте кольца (`start > 0`):
    /// после него у слоя есть только ключи с `start`, и продолжить с
    /// позиции `n` можно, лишь если окно `[n+1-w, n)` не ниже `start`.
    pub window: usize,
}

pub const RING_SLACK: usize = 2048;

pub enum LayerCache {
    Full(KvCacheLayer),
    Linear(GatedDeltaNetState),
    Conv(ConvState),
}

pub struct KvCache {
    pub layers: Vec<LayerCache>,
    pub seq_len: usize,
    pub max_seq: usize,
    /// Захваченный CUDA-граф шага декода над ЭТИМ кэшем (он ссылается на его
    /// буферы) — живёт между ходами чата, чтобы не захватывать заново
    /// (см. [`crate::generate::generate_graph_streaming_resume`]).
    pub decode_graph: DecodeGraphSlot,
}

/// Граф шага декода вместе с его device-состоянием (позиция, токен, логиты):
/// граф пишет и читает именно эти буферы. `weights_key` — какие веса он видел
/// ([`DecoderModel::graph_weights_key`]); сменились — граф негоден.
pub struct CachedDecodeGraph {
    pub graph: std::sync::Arc<cudarc::driver::CudaGraph>,
    pub state: DecodeState,
    pub weights_key: (u64, u64),
}

/// Слот графа в [`KvCache`].
#[derive(Default)]
pub struct DecodeGraphSlot(Option<CachedDecodeGraph>);

// SAFETY: объекты графа CUDA не синхронизированы внутри и требуют лишь
// внешней сериализации вызовов. Слот доступен только через `&mut KvCache`
// (запуск — из цикла генерации, владеющего кэшем), параллельных вызовов нет.
unsafe impl Send for DecodeGraphSlot {}
unsafe impl Sync for DecodeGraphSlot {}

impl DecodeGraphSlot {
    /// Забрать граф, если он снят с тех же весов.
    pub fn take_valid(&mut self, key: (u64, u64)) -> Option<CachedDecodeGraph> {
        if crate::ablit::is_active() {
            return None;
        }
        match self.0.take() {
            Some(g) if g.weights_key == key => Some(g),
            _ => None,
        }
    }

    pub fn put(&mut self, g: CachedDecodeGraph) {
        self.0 = Some(g);
    }

    pub fn clear(&mut self) {
        self.0 = None;
    }

    pub fn is_some(&self) -> bool {
        self.0.is_some()
    }
}

fn deep_copy(src: &Tensor) -> Result<Tensor, ModelError> {
    let mut dst = Tensor::zeros(src.dims().to_vec(), src.dtype(), src.device())
        .map_err(|e| ModelError::Forward(e.to_string()))?;
    dst.copy_from(src).map_err(|e| ModelError::Forward(e.to_string()))?;
    Ok(dst)
}

pub struct LinearSnapshot {
    conv_dev: Option<Tensor>,
    ssm_dev: Option<Tensor>,
    conv_host: Option<Vec<f32>>,
    ssm_host: Option<Vec<f32>>,
}

impl KvCache {
    pub fn alloc_linear_snapshot(&self) -> Result<Vec<LinearSnapshot>, ModelError> {
        self.snapshot_linear()
    }

    pub fn save_linear_into(&self, snap: &mut [LinearSnapshot]) -> Result<(), ModelError> {
        let mut i = 0;
        for l in &self.layers {
            let LayerCache::Linear(st) = l else { continue };
            let s = snap.get_mut(i).ok_or_else(|| {
                ModelError::Shape("save_linear_into: снапшот короче числа linear-слоёв".into())
            })?;
            i += 1;
            if let (Some(src), Some(dst)) = (&st.conv_state_dev, s.conv_dev.as_mut()) {
                dst.copy_from(src).map_err(|e| ModelError::Forward(e.to_string()))?;
            }
            if let (Some(src), Some(dst)) = (&st.ssm_state_dev, s.ssm_dev.as_mut()) {
                dst.copy_from(src).map_err(|e| ModelError::Forward(e.to_string()))?;
            }
            if let Some(v) = s.conv_host.as_mut() {
                v.copy_from_slice(&st.conv_state);
            }
            if let Some(v) = s.ssm_host.as_mut() {
                v.copy_from_slice(&st.ssm_state);
            }
        }
        Ok(())
    }

    pub fn snapshot_linear(&self) -> Result<Vec<LinearSnapshot>, ModelError> {
        let mut out = Vec::new();
        for l in &self.layers {
            let LayerCache::Linear(st) = l else { continue };
            let snap = if st.conv_state_dev.is_some() || st.ssm_state_dev.is_some() {
                LinearSnapshot {
                    conv_dev: match &st.conv_state_dev {
                        Some(t) => Some(deep_copy(t)?),
                        None => None,
                    },
                    ssm_dev: match &st.ssm_state_dev {
                        Some(t) => Some(deep_copy(t)?),
                        None => None,
                    },
                    conv_host: None,
                    ssm_host: None,
                }
            } else {
                LinearSnapshot {
                    conv_dev: None,
                    ssm_dev: None,
                    conv_host: Some(st.conv_state.clone()),
                    ssm_host: Some(st.ssm_state.clone()),
                }
            };
            out.push(snap);
        }
        Ok(out)
    }

    /// Полный снимок linear-состояния: и host-векторы, и device-зеркала.
    ///
    /// [`Self::snapshot_linear`] берёт ТОЛЬКО одну половину (dev, если зеркала
    /// уже созданы, иначе host) — для префикс-KV между ходами этого мало:
    /// префилл живёт в dev-зеркалах, а `sync_decode_dev_state` перед декодом
    /// пересеивает их из host. Расхождение любой из половин ломает
    /// продолжение диалога с сохранённой точки.
    pub fn snapshot_linear_full(&self) -> Result<Vec<LinearSnapshot>, ModelError> {
        let mut out = Vec::new();
        for l in &self.layers {
            let LayerCache::Linear(st) = l else { continue };
            out.push(LinearSnapshot {
                conv_dev: match &st.conv_state_dev {
                    Some(t) => Some(deep_copy(t)?),
                    None => None,
                },
                ssm_dev: match &st.ssm_state_dev {
                    Some(t) => Some(deep_copy(t)?),
                    None => None,
                },
                conv_host: Some(st.conv_state.clone()),
                ssm_host: Some(st.ssm_state.clone()),
            });
        }
        Ok(out)
    }

    pub fn restore_linear(&mut self, snap: &[LinearSnapshot]) -> Result<(), ModelError> {
        let mut i = 0;
        for l in self.layers.iter_mut() {
            let LayerCache::Linear(st) = l else { continue };
            let s = snap.get(i).ok_or_else(|| {
                ModelError::Shape("restore_linear: снапшот короче числа linear-слоёв".into())
            })?;
            i += 1;
            if let (Some(src), Some(dst)) = (&s.conv_dev, st.conv_state_dev.as_mut()) {
                dst.copy_from(src).map_err(|e| ModelError::Forward(e.to_string()))?;
            }
            if let (Some(src), Some(dst)) = (&s.ssm_dev, st.ssm_state_dev.as_mut()) {
                dst.copy_from(src).map_err(|e| ModelError::Forward(e.to_string()))?;
            }
            if let Some(v) = &s.conv_host {
                st.conv_state.copy_from_slice(v);
            }
            if let Some(v) = &s.ssm_host {
                st.ssm_state.copy_from_slice(v);
            }
        }
        Ok(())
    }

    /// Самое дальнее начало ring-окна среди full-attention слоёв: ниже этой
    /// позиции префикс уже вытеснен, и продолжать с неё нельзя (для
    /// sliding-слоёв кэш держит только последние W токенов).
    /// Можно ли продолжить с позиции `n` (кэш усечён до `n` токенов): новым
    /// токенам sliding-слоя нужны ключи `[n+1-w, n)`, а после поворота
    /// кольца они есть только с `start`. Сравнение с одним `start` (как в
    /// [`Self::ring_start_max`]) пропускало случай, когда окно уходит ниже
    /// `start`: внимание молча урезалось, и ход с кэшем расходился с ходом
    /// без кэша.
    pub fn ring_resumable_at(&self, n: usize) -> bool {
        self.layers.iter().all(|l| match l {
            LayerCache::Full(f) if f.start > 0 => f.start + f.window.saturating_sub(1) <= n,
            _ => true,
        })
    }

    pub fn ring_start_max(&self) -> usize {
        self.layers
            .iter()
            .filter_map(|l| match l {
                LayerCache::Full(f) => Some(f.start),
                LayerCache::Linear(_) | LayerCache::Conv(_) => None,
            })
            .max()
            .unwrap_or(0)
    }

    pub fn reset(&mut self) {
        self.seq_len = 0;
        for l in &mut self.layers {
            match l {
                LayerCache::Linear(s) => s.reset(),
                LayerCache::Full(f) => f.start = 0,
                LayerCache::Conv(c) => {
                    if let Ok(z) = Tensor::zeros(c.state.dims().to_vec(), c.state.dtype(), c.state.device()) {
                        c.state = z;
                    }
                }
            }
        }
    }

    /// Переселяет содержимое кэша в host-RAM: буферы слоёв заменяются
    /// CPU-копиями, VRAM возвращается пулу. Возвращает, сколько байт VRAM
    /// освободилось (не всё из этого едет через шину: device-зеркала GDN
    /// просто сбрасываются — их источник истины и так в RAM).
    ///
    /// Зачем: пока идёт вложенная генерация (субагент, сводка), посчитанный
    /// контекст диалога держит гигабайты VRAM, а вложенному прогону их не
    /// хватает. Перевезти префикс через PCIe и привезти обратно дешевле, чем
    /// потерять его и префиллить историю заново: 220 МБ идут ~40 мс в обе
    /// стороны против единиц секунд на префилл тех же токенов.
    ///
    /// Состояние кэша (`seq_len`, `start` слоёв) не меняется — переезжают
    /// только данные. Forward по «припаркованному» кэшу упадёт на
    /// несовпадении устройств, это осознанно: молча считать по пустому
    /// буферу хуже, чем громко отказать.
    pub fn park_to_host(&mut self) -> Result<usize, ModelError> {
        // Буферы переезжают — захваченный граф ссылался бы на старые адреса.
        self.decode_graph.clear();
        let mut moved = 0;
        for l in self.layers.iter_mut() {
            match l {
                LayerCache::Full(f) => {
                    moved += park_tensor(&mut f.k)?;
                    moved += park_tensor(&mut f.v)?;
                    if let Some(t) = f.k_scale.as_mut() {
                        moved += park_tensor(t)?;
                    }
                    if let Some(t) = f.v_scale.as_mut() {
                        moved += park_tensor(t)?;
                    }
                }
                LayerCache::Linear(st) => {
                    // У GDN источник истины — host-векторы, а device-зеркала
                    // пересеиваются из них (`sync_to_device`). Поэтому их не
                    // возим, а сбрасываем — предварительно считав то, что
                    // дописал graph-декод.
                    st.sync_to_host().coerr()?;
                    moved += tensor_bytes(st.conv_state_dev.as_ref());
                    moved += tensor_bytes(st.ssm_state_dev.as_ref());
                    st.conv_state_dev = None;
                    st.ssm_state_dev = None;
                }
                LayerCache::Conv(c) => moved += park_tensor(&mut c.state)?,
            }
        }
        Ok(moved)
    }

    /// Обратный переезд: [`Self::park_to_host`] наоборот.
    pub fn unpark_to(&mut self, device: Device) -> Result<usize, ModelError> {
        self.decode_graph.clear();
        let mut moved = 0;
        for l in self.layers.iter_mut() {
            if let LayerCache::Conv(c) = l {
                moved += unpark_tensor(&mut c.state, device)?;
                continue;
            }
            let LayerCache::Full(f) = l else { continue };
            moved += unpark_tensor(&mut f.k, device)?;
            moved += unpark_tensor(&mut f.v, device)?;
            if let Some(t) = f.k_scale.as_mut() {
                moved += unpark_tensor(t, device)?;
            }
            if let Some(t) = f.v_scale.as_mut() {
                moved += unpark_tensor(t, device)?;
            }
        }
        Ok(moved)
    }

    /// Содержимое лежит в host-RAM — до forward'а нужен [`Self::unpark_to`].
    pub fn is_parked(&self) -> bool {
        self.layers.iter().any(|l| match l {
            LayerCache::Full(f) => f.k.device() == Device::Cpu,
            LayerCache::Linear(_) => false,
            LayerCache::Conv(c) => c.state.device() == Device::Cpu,
        })
    }

    /// Сколько VRAM держат буферы слоёв прямо сейчас.
    pub fn device_bytes(&self) -> usize {
        let mut total = 0;
        for l in &self.layers {
            match l {
                LayerCache::Full(f) => {
                    for t in [Some(&f.k), Some(&f.v), f.k_scale.as_ref(), f.v_scale.as_ref()] {
                        if let Some(t) = t {
                            if t.device() != Device::Cpu {
                                total += tensor_bytes(Some(t));
                            }
                        }
                    }
                }
                LayerCache::Linear(st) => {
                    total += tensor_bytes(st.conv_state_dev.as_ref());
                    total += tensor_bytes(st.ssm_state_dev.as_ref());
                }
                LayerCache::Conv(c) => {
                    if c.state.device() != Device::Cpu {
                        total += tensor_bytes(Some(&c.state));
                    }
                }
            }
        }
        total
    }
}

fn tensor_bytes(t: Option<&Tensor>) -> usize {
    t.map(|t| t.dtype().bytes_for_numel(t.numel())).unwrap_or(0)
}

/// Дорастить `[b, h, n, d]` по оси `n` до `len` нулями справа, строки `0..n`
/// — байт в байт (любой dtype, включая MXFP8). Устройство не меняется.
fn grow_dim2(t: &mut Tensor, len: usize) -> Result<(), ModelError> {
    let mut dims = t.dims().to_vec();
    if dims.len() != 4 || len <= dims[2] {
        return Ok(());
    }
    dims[2] = len - dims[2];
    let pad = Tensor::zeros(dims, t.dtype(), t.device()).coerr()?;
    *t = Tensor::cat(&[&*t, &pad], 2).coerr()?;
    Ok(())
}

impl KvCache {
    /// Экспорт головы плотного KV-кэша (`Plain`: Qwen3, Llama, Gemma3/4 и т.д.) в общий [`crate::kv_head::KvHeadBundle`].
    pub fn export_kv_head(&self, ids: &[u32], at: Option<usize>) -> Result<Option<crate::kv_head::KvHeadBundle>, ModelError> {
        let len = at.filter(|&a| a > 0 && a <= ids.len()).unwrap_or(ids.len());
        if len == 0 || len > self.seq_len || self.layers.is_empty() {
            return Ok(None);
        }
        let mut tensors = Vec::with_capacity(self.layers.len() * 2);
        for (l, layer) in self.layers.iter().enumerate() {
            let LayerCache::Full(lc) = layer else {
                return Ok(None);
            };
            if lc.start > 0 || lc.k.dims().len() != 4 || lc.k.dims()[2] < len {
                return Ok(None);
            }
            let ks = lc.k.narrow(2, 0, len).coerr()?.contiguous().coerr()?;
            let vs = lc.v.narrow(2, 0, len).coerr()?.contiguous().coerr()?;
            tensors.push(crate::kv_head::TensorBlob::from_tensor(format!("kv.{l}.k"), &ks)?);
            tensors.push(crate::kv_head::TensorBlob::from_tensor(format!("kv.{l}.v"), &vs)?);
            if let Some(s) = &lc.k_scale {
                let ss = s.narrow(2, 0, len).coerr()?.contiguous().coerr()?;
                tensors.push(crate::kv_head::TensorBlob::from_tensor(format!("kv.{l}.ks"), &ss)?);
            }
            if let Some(s) = &lc.v_scale {
                let ss = s.narrow(2, 0, len).coerr()?.contiguous().coerr()?;
                tensors.push(crate::kv_head::TensorBlob::from_tensor(format!("kv.{l}.vs"), &ss)?);
            }
        }
        Ok(Some(crate::kv_head::KvHeadBundle::new("plain", ids[..len].to_vec(), tensors)))
    }

    /// Импорт головы плотного KV-кэша из [`crate::kv_head::KvHeadBundle`].
    pub fn import_kv_head(&mut self, head: &crate::kv_head::KvHeadBundle) -> Result<bool, ModelError> {
        if head.arch != "plain" {
            return Ok(false);
        }
        let len = head.ids.len();
        if len == 0 || len > self.max_seq {
            return Err(ModelError::Forward(format!("plain import_kv_head: длина {len} > max_seq {}", self.max_seq)));
        }
        for (l, layer) in self.layers.iter_mut().enumerate() {
            let LayerCache::Full(lc) = layer else {
                return Err(ModelError::Forward(format!("plain import_kv_head: слой {l} не Full")));
            };
            let kb = head.tensor(&format!("kv.{l}.k")).ok_or_else(|| ModelError::Forward(format!("нет kv.{l}.k")))?;
            let vb = head.tensor(&format!("kv.{l}.v")).ok_or_else(|| ModelError::Forward(format!("нет kv.{l}.v")))?;
            let cap = lc.k.dims()[2];
            if kb.shape.len() != 4
                || kb.shape[2] != len
                || kb.shape[0] != lc.k.dims()[0]
                || kb.shape[1] != lc.k.dims()[1]
                || kb.shape[3] != lc.k.dims()[3]
                || kb.dtype != lc.k.dtype()
                || vb.shape != kb.shape
                || vb.dtype != lc.v.dtype()
            {
                return Err(ModelError::Forward(format!("plain import_kv_head: несовпадение формы/dtype слоя {l}")));
            }
            let dev = lc.k.device();
            let mut kt = kb.to_tensor(dev)?;
            let mut vt = vb.to_tensor(dev)?;
            grow_dim2(&mut kt, cap)?;
            grow_dim2(&mut vt, cap)?;
            lc.k = kt;
            lc.v = vt;
            if let Some(ks_dst) = lc.k_scale.as_mut() {
                let b = head.tensor(&format!("kv.{l}.ks")).ok_or_else(|| ModelError::Forward(format!("нет kv.{l}.ks")))?;
                let mut t = b.to_tensor(dev)?;
                grow_dim2(&mut t, cap)?;
                *ks_dst = t;
            }
            if let Some(vs_dst) = lc.v_scale.as_mut() {
                let b = head.tensor(&format!("kv.{l}.vs")).ok_or_else(|| ModelError::Forward(format!("нет kv.{l}.vs")))?;
                let mut t = b.to_tensor(dev)?;
                grow_dim2(&mut t, cap)?;
                *vs_dst = t;
            }
            lc.start = 0;
        }
        self.seq_len = len;
        self.decode_graph.clear();
        Ok(true)
    }
}

fn park_tensor(t: &mut Tensor) -> Result<usize, ModelError> {
    if t.device() == Device::Cpu {
        return Ok(0);
    }
    let bytes = tensor_bytes(Some(t));
    *t = t.to_device(Device::Cpu).coerr()?;
    Ok(bytes)
}

fn unpark_tensor(t: &mut Tensor, device: Device) -> Result<usize, ModelError> {
    if t.device() == device {
        return Ok(0);
    }
    let bytes = tensor_bytes(Some(t));
    *t = t.to_device(device).coerr()?;
    Ok(bytes)
}

impl LinearSnapshot {
    /// Переселить снимок linear-состояния в host-RAM — см.
    /// [`KvCache::park_to_host`]. Device-половина снимка переезжает как есть:
    /// host-половина (`*_host`) и так лежит в RAM.
    pub fn park_to_host(&mut self) -> Result<usize, ModelError> {
        let mut moved = 0;
        if let Some(t) = self.conv_dev.as_mut() {
            moved += park_tensor(t)?;
        }
        if let Some(t) = self.ssm_dev.as_mut() {
            moved += park_tensor(t)?;
        }
        Ok(moved)
    }

    pub fn unpark_to(&mut self, device: Device) -> Result<usize, ModelError> {
        let mut moved = 0;
        if let Some(t) = self.conv_dev.as_mut() {
            moved += unpark_tensor(t, device)?;
        }
        if let Some(t) = self.ssm_dev.as_mut() {
            moved += unpark_tensor(t, device)?;
        }
        Ok(moved)
    }

    /// Сколько VRAM держит device-половина снимка прямо сейчас.
    pub fn device_bytes(&self) -> usize {
        [self.conv_dev.as_ref(), self.ssm_dev.as_ref()]
            .into_iter()
            .flatten()
            .filter(|t| t.device() != Device::Cpu)
            .map(|t| tensor_bytes(Some(t)))
            .sum()
    }
}

pub struct DecodeState {
    pub input: Tensor,
    pub pos_dev: Tensor,
    /// Позиция RoPE шага: равна `pos_dev`, кроме декода после M-RoPE-промпта
    /// (холст картинок MiniCPM/Qwen-VL): там слот KV идёт по токенам, а
    /// позиция — со сдвигом ([`RopePositions::Shifted`]).
    pub rope_pos_dev: Tensor,
    pub tcache_dev: Tensor,
    pub ring_pos_dev: Tensor,
    pub ring_len_dev: Tensor,
    pub rope_cos: Tensor,
    pub rope_sin: Tensor,
    /// Таблицы RoPE sliding-слоёв, когда они отличаются от global (Gemma:
    /// другая база И другая ширина головы). `None` — RoPE один на всю модель.
    pub rope_cos_local: Option<Tensor>,
    pub rope_sin_local: Option<Tensor>,
    pub logits: Tensor,
}

/// Диагностика `SYN_ATTN_SPARSITY=<шагов>`: на шаге декода считает на хосте
/// точные веса внимания последнего запроса по всему MXFP8-кэшу слоя и
/// печатает, сколько позиций держат массу 1−ε (ε = 1e-2, 1e-3, 5e-4, 1e-4):
/// столько строк V пришлось бы прочитать разреженному чтению.
fn attn_sparsity_probe(q: &Tensor, k: &Tensor, ks: &Tensor, t: usize, scale: f32, nh: usize, nkv: usize, hd: usize) {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    static LEFT: std::sync::OnceLock<AtomicUsize> = std::sync::OnceLock::new();
    let left = LEFT.get_or_init(|| {
        AtomicUsize::new(std::env::var("SYN_ATTN_SPARSITY").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
    });
    if left.load(Relaxed) == 0 {
        return;
    }
    left.fetch_sub(1, Relaxed);
    let run = || -> Result<String, synaptix_core::error::SynaptixError> {
        let tq = q.dims()[2];
        // Буферы кэша — целиком (вид по длине у MXFP8 на карте не уплотняется):
        // шаг строк — ёмкость `cap`, а не `t`.
        let cap = k.dims()[2];
        let qh = q.to_dtype(DType::F32)?.contiguous()?.to_device(Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
        let kb = k.to_device(Device::Cpu)?.to_bytes()?;
        let sb = ks.to_device(Device::Cpu)?.to_bytes()?;
        let lut: Vec<f32> = (0..=255u8).map(synaptix_core::quant::mxfp8::e4m3_to_f32).collect();
        let eps = [1e-2f64, 1e-3, 5e-4, 1e-4];
        let rep = nh / nkv;
        use rayon::prelude::*;
        let per_head: Vec<[usize; 4]> = (0..nh)
            .into_par_iter()
            .map(|h| {
                let g = h / rep;
                let qrow = &qh[((h * tq) + tq - 1) * hd..((h * tq) + tq) * hd];
                let mut sc = vec![0f32; t];
                for (j, o) in sc.iter_mut().enumerate() {
                    let row = &kb[(g * cap + j) * hd..(g * cap + j + 1) * hd];
                    let srow = &sb[(g * cap + j) * (hd / 32)..(g * cap + j + 1) * (hd / 32)];
                    let mut acc = 0f32;
                    for b in 0..hd / 32 {
                        let f = f32::from_bits((srow[b] as u32) << 23);
                        let mut a = 0f32;
                        for d in b * 32..b * 32 + 32 {
                            a += lut[row[d] as usize] * qrow[d];
                        }
                        acc += a * f;
                    }
                    *o = acc * scale;
                }
                let m = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut w: Vec<f64> = sc.iter().map(|x| ((x - m) as f64).exp()).collect();
                let total: f64 = w.iter().sum();
                w.sort_by(|a, b| b.total_cmp(a));
                let mut out = [t; 4];
                let mut cum = 0f64;
                let mut e = 0;
                for (i, x) in w.iter().enumerate() {
                    cum += x;
                    while e < 4 && total - cum <= eps[e] * total {
                        out[e] = i + 1;
                        e += 1;
                    }
                    if e == 4 {
                        break;
                    }
                }
                out
            })
            .collect();
        let mut line = format!("[ATTN_SPARSITY] T={t}");
        for (e, eps) in eps.iter().enumerate() {
            let mut v: Vec<usize> = per_head.iter().map(|x| x[e]).collect();
            v.sort();
            // Строк V на KV-голову: объединение по группе ≤ сумма.
            let sum: usize = v.iter().sum();
            line += &format!(" | ε={eps:e}: мед {} макс {} сумма {} ({:.2}% от {}·T)", v[v.len() / 2], v[v.len() - 1], sum, 100.0 * sum as f64 / (nh * t) as f64, nh);
        }
        Ok(line)
    };
    match run() {
        Ok(l) => eprintln!("{l}"),
        Err(e) => eprintln!("[ATTN_SPARSITY] ошибка: {e}"),
    }
}

impl DecodeState {
    pub fn update(&mut self, token: u32, pos: u32) -> Result<(), ModelError> {
        self.update_ring(token, pos, 0)
    }

    pub fn update_ring(&mut self, token: u32, pos: u32, ring_start: u32) -> Result<(), ModelError> {
        self.update_ring_shifted(token, pos, ring_start, 0)
    }

    /// Как [`Self::update`], но позиция RoPE — `pos + rope_delta` (декод
    /// после M-RoPE-промпта; слот KV остаётся `pos`).
    pub fn update_shifted(&mut self, token: u32, pos: u32, rope_delta: i64) -> Result<(), ModelError> {
        self.update_ring_shifted(token, pos, 0, rope_delta)
    }

    pub fn update_ring_shifted(&mut self, token: u32, pos: u32, ring_start: u32, rope_delta: i64) -> Result<(), ModelError> {
        let rope_pos = (pos as i64 + rope_delta).max(0) as u32;
        self.input.write_host_u32(&[token]).coerr()?;
        self.pos_dev.write_host_u32(&[pos]).coerr()?;
        self.rope_pos_dev.write_host_u32(&[rope_pos]).coerr()?;
        self.tcache_dev.write_host_u32(&[pos + 1]).coerr()?;
        self.ring_pos_dev.write_host_u32(&[pos - ring_start]).coerr()?;
        self.ring_len_dev.write_host_u32(&[pos + 1 - ring_start]).coerr()?;
        Ok(())
    }

    /// Batched per-row update: `tokens`/`positions` length = batch (the state's
    /// row count). Each row appends its token at its own absolute position
    /// (per-row RoPE + KV length). Used for batched CFG decode (cond+uncond).
    pub fn update_batched(&mut self, tokens: &[u32], positions: &[u32]) -> Result<(), ModelError> {
        self.input.write_host_u32(tokens).coerr()?;
        self.pos_dev.write_host_u32(positions).coerr()?;
        self.rope_pos_dev.write_host_u32(positions).coerr()?;
        let tcache: Vec<u32> = positions.iter().map(|p| p + 1).collect();
        self.tcache_dev.write_host_u32(&tcache).coerr()?;
        Ok(())
    }
}

/// Device-резидентное состояние для CUDA-graph **prefill chunk'а** (`forward_prefill_dev`).
///
/// Аналог [`DecodeState`] для случая T = `chunk_size` > 1. Все буферы аллоцированы
/// один раз, размеры от значений `pos_start`/токенов не зависят → один граф
/// валиден для любого chunk'а (одного и того же размера). Перед replay'ем
/// `PrefillState::update` host→device-копирует ids + позицию в стабильные адреса.
///
/// Поля:
/// - `chunk_size` — T токенов в одном chunk'е, известно при capture.
/// - `input` `[1, chunk_size]` U32 — ids текущего chunk'а.
/// - `pos_start` `[1]` U32 — абсолютная позиция первого токена chunk'а (=
///   `seq_pos` для `kv_append_dev`, `start_pos` для `rope_apply_dev`).
/// - `tcache_dev` `[1]` U32 — `pos_start + chunk_size` (активная длина KV после
///   `kv_append_dev`, передаётся в `flash_attention_dev`).
/// - `rope_cos`/`rope_sin` — те же дублированные таблицы что и в `DecodeState`
///   (`[rope_capacity, rotary_dim]`, dtype = compute), ядро rope сэмплит по
///   `(pos_start + t) * rotary_dim + d`.
/// - `logits` `[1, vocab_size]` — выход lm_head для **последнего** токена chunk'а
///   (только он используется для сэмплинга следующего токена в decode).
pub struct PrefillState {
    pub chunk_size: usize,
    pub input: Tensor,
    pub pos_start: Tensor,
    pub tcache_dev: Tensor,
    pub rope_cos: Tensor,
    pub rope_sin: Tensor,
    pub logits: Tensor,
    pub hidden: Tensor,
}

impl PrefillState {
    /// In-place host→device запись ids и позиции в стабильные буферы. Длина
    /// `tokens` должна совпадать с `chunk_size` (граф captured под фиксированный
    /// T — частичные chunk'и обрабатывает host-fallback в pipeline'е).
    pub fn update(&mut self, tokens: &[u32], pos_start: u32) -> Result<(), ModelError> {
        if tokens.len() != self.chunk_size {
            return Err(ModelError::Shape(format!(
                "PrefillState::update: tokens.len {} != chunk_size {}",
                tokens.len(),
                self.chunk_size
            )));
        }
        self.input.write_host_u32(tokens).coerr()?;
        self.pos_start.write_host_u32(&[pos_start]).coerr()?;
        self.tcache_dev
            .write_host_u32(&[pos_start + self.chunk_size as u32])
            .coerr()?;
        Ok(())
    }
}

impl DecoderModel {
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        cfg: &DecoderConfig,
        weights: &dyn WeightSource,
        device: Device,
        compute: DType,
        attn_w: DType,
        mlp_w: DType,
        lm_head_dtype: DType,
        embed_dtype: DType,
        rope_capacity: usize,
    ) -> Result<Self, ModelError> {
        let f = || Self::build_ext(cfg, weights, device, None, compute, attn_w, mlp_w, lm_head_dtype, embed_dtype, rope_capacity);
        // На NPU веса — параметры графа (статичные буферы контекста), иначе
        // int8-матрицы считались бы входами шага.
        if matches!(device, Device::Npu(_)) {
            return synaptix_core::backend::with_param_upload(f);
        }
        f()
    }

    /// Авто-выбор резидент/offload для генерации. Пробует резидентную загрузку
    /// (блоки на GPU → быстрый decode); при нехватке VRAM (OOM на любом весе) —
    /// пере-собирает блоки CPU-резидентно с host-stream (pinned-H2D per-block в
    /// `forward`, как DiT-блоки LTX) → работает при ЛЮБОМ объёме свободной VRAM
    /// ценой PCIe-стрима каждого блока. Управление [`set_offload_mode`]:
    /// `Resident` — всегда резидент; `Offload` — всегда offload; иначе
    /// (`Auto`, default) — резидент с откатом в offload при OOM. На
    /// CPU-устройстве всегда резидент.
    #[allow(clippy::too_many_arguments)]
    pub fn build_auto(
        cfg: &DecoderConfig,
        weights: &dyn WeightSource,
        device: Device,
        compute: DType,
        attn_w: DType,
        mlp_w: DType,
        lm_head_dtype: DType,
        embed_dtype: DType,
        rope_capacity: usize,
    ) -> Result<Self, ModelError> {
        let mode = offload_mode();
        let resident = |()| Self::build_ext(cfg, weights, device, None, compute, attn_w, mlp_w, lm_head_dtype, embed_dtype, rope_capacity);
        let offload = |()| Self::build_ext(cfg, weights, device, Some(Device::Cpu), compute, attn_w, mlp_w, lm_head_dtype, embed_dtype, rope_capacity);

        if matches!(device, Device::Npu(_)) {
            return synaptix_core::backend::with_param_upload(|| resident(()));
        }
        if device.is_cpu() || mode == OffloadMode::Resident {
            return resident(());
        }
        if mode == OffloadMode::Offload {
            return offload(());
        }
        match resident(()) {
            Ok(m) => Ok(m),
            Err(e) if is_oom_err(&e) => {
                // Всё, что успела занять неудачная попытка (веса, транзиенты
                // кванта), — драйверу, из всех пулов, а не только default.
                if let Device::Cuda(o) = device {
                    let _ = synaptix_core::device::cuda::synchronize_all(o);
                    let _ = synaptix_core::memory::cuda_pool::hard_trim_all_pools_device(o);
                }
                offload(())
            }
            Err(e) => Err(e),
        }
    }

    /// Как [`Self::build`], но блоки строятся на `block_device` (Some(Cpu) =
    /// host-stream: CPU-резидент, per-block стрим на GPU в forward с pinned-H2D
    /// префетчем). Embed/rope/lm_head остаются на `device`. Host-stream работает
    /// в `forward_hidden_states` (текст-энкодер) и `forward` (генерация: prefill
    /// + decode, full + linear-mixer, персистентный KV).
    #[allow(clippy::too_many_arguments)]
    pub fn build_ext(
        cfg: &DecoderConfig,
        weights: &dyn WeightSource,
        device: Device,
        block_device: Option<Device>,
        compute: DType,
        attn_w: DType,
        mlp_w: DType,
        lm_head_dtype: DType,
        embed_dtype: DType,
        rope_capacity: usize,
    ) -> Result<Self, ModelError> {
        let eps = cfg.rms_norm_eps;
        let one_plus = cfg.norm_gain == NormGain::OnePlus;
        // MoE в оффлоаде: стримить блоки она не умеет (`Block::to_device`), да
        // и незачем — почти весь её вес в экспертах. Блоки остаются на карте,
        // эксперты уходят в RAM и ездят через кэш.
        let expert_offload = (cfg.moe_branch().is_some() || cfg.has_moe_ffn())
            && matches!(device, Device::Cuda(_))
            && block_device.is_some_and(|d| d.is_cpu());
        let b_dev = if expert_offload { device } else { block_device.unwrap_or(device) };
        let expert_cache = expert_offload.then(|| {
            // Ёмкость на загрузке — минимальная: память нужна весам. Под фазу
            // её поднимет `fit_expert_cache`; потолок — «сколько влезет».
            let c = crate::moe::ExpertCache::new(device, 64usize << 30);
            c.set_capacity(crate::moe::MIN_CACHE_BYTES);
            c
        });
        // Эксперты в RAM из квантованного бандла — лениво, срезом стопки при
        // промахе кэша, через закреплённое зеркало (DMA ~40 ГБ/с), а не
        // копией всех экспертов в обычной RAM (8–12 ГБ/с через страничный кэш).
        let (expert_source, host_mirror) = match expert_offload.then(|| expert_stacks_for(cfg, weights)).flatten() {
            Some(stacks) => {
                let mirror = crate::expert_mirror::host_mirror(&crate::expert_mirror::mirror_ranges(&*stacks, device), "llm");
                eprintln!("[llm] эксперты в RAM: читаются из бандла по одному{}", if mirror.is_some() { " через закреплённое зеркало" } else { "" });
                (Some(stacks), mirror)
            }
            None => (None, None),
        };
        let placement = expert_placement_probe(cfg, weights, device);
        if let (Some(p), Some(cache)) = (&placement, &expert_cache) {
            if let Some(live) = &p.live {
                live.set_offloaded(cache.clone(), host_mirror.as_ref().map(|(_, b)| *b as u64));
            }
        }
        let host_mirror = host_mirror.map(|(g, _)| g);
        // Слой экспертов в оффлоаде: лениво из бандла, если его стопки там
        // квантованы, иначе копией в RAM.
        let load_offloaded_moe = |prefix: &str, mcfg: crate::moe::MoeConfig, cache: &std::sync::Arc<crate::moe::ExpertCache>, l: usize| {
            match &expert_source {
                Some(stacks) if crate::expert_mirror::has_lazy_stacks(&**stacks, l) => crate::moe::MoeFfn::load_lazy(
                    weights,
                    prefix,
                    mcfg,
                    device,
                    compute,
                    mlp_w,
                    cache.clone(),
                    l,
                    std::sync::Arc::new(crate::expert_mirror::BundleExperts::new(stacks.clone())),
                ),
                _ => crate::moe::MoeFfn::load_offloaded(weights, prefix, mcfg, device, compute, mlp_w, cache.clone(), l),
            }
        };

        // Опциональный блочный поворот Адамара (PrismML Ternary Bonsai):
        // читается из `prism_hadamard.json` внутри `.syn`-бандла.
        let hadamard_cfg: Option<(usize, std::collections::HashMap<usize, Tensor>, bool)> = weights
            .bundle_loader()
            .and_then(|bl| bl.read_file("prism_hadamard.json"))
            .and_then(|raw| serde_json::from_slice::<serde_json::Value>(&raw).ok())
            .and_then(|v| {
                let bs = v.get("block_size")?.as_u64()? as usize;
                let inv_emb = v.get("inverse_embed").and_then(|x| x.as_bool()).unwrap_or(false);
                let mut signs = std::collections::HashMap::new();
                if let Some(obj) = v.get("signs").and_then(|x| x.as_object()) {
                    for (k_str, arr) in obj {
                        let Ok(width) = k_str.parse::<usize>() else { continue };
                        let Some(vals) = arr.as_array() else { continue };
                        let vec: Vec<f32> = vals.iter().filter_map(|x| x.as_f64().map(|f| f as f32)).collect();
                        if vec.len() == width {
                            if let Ok(t) = Tensor::from_vec(vec, vec![width], device) {
                                signs.insert(width, t);
                            }
                        }
                    }
                }
                eprintln!("[hadamard] загружен prism_hadamard.json: block_size={bs}, widths={:?}, inverse_embed={inv_emb}", signs.keys().collect::<Vec<_>>());
                Some((bs, signs, inv_emb))
            });
        let wrap_hadamard = |qw: QuantWeight| -> Result<QLinear, ModelError> {
            if qw.dtype() == DType::Ggml(synaptix_core::quant::GgmlType::Ptq1_0) {
                if let Some((bs, signs, _)) = &hadamard_cfg {
                    let s = match signs.get(&qw.k()) {
                        Some(t) if t.device() == qw.device() => Some(t.clone()),
                        Some(t) => Some(t.to_device(qw.device()).map_err(|e| ModelError::Load(e.to_string()))?),
                        None => None,
                    };
                    return Ok(QLinear::Hadamard { weight: qw, block_size: *bs, signs: s });
                }
            }
            Ok(QLinear::Quant(qw))
        };

        let qlin = |key: &str, wq: DType| -> Result<QLinear, ModelError> {
            if let Some(prequant) = weights.quant(key, if b_dev == device { device } else { b_dev }) {
                let qw = prequant?;
                // NVFP4 из бандла приходит сырым: перемешанную копию строит
                // первое умножение — уже под активации, и сырой packed в пуле
                // весов остаётся зарезервированным (резерв ×2, OOM у 27B).
                // Строим её сразу: packed освобождается и идёт под следующий вес.
                if qw.dtype() == DType::NVFP4 && qw.device().is_cuda() {
                    let _ = qw.ensure_shuffled();
                }
                return wrap_hadamard(qw);
            }
            if wq.is_quantized() && quant_on_load(device) {
                let w = weights.tensor(key, device, DType::F16)?;
                let q = QLinear::build(w, wq, compute)?;
                return if b_dev == device { Ok(q) } else { q.to_device(b_dev) };
            }
            let qd = if quant_on_load(device) { wq } else { compute };
            let wdt = if qd.is_quantized() { DType::F16 } else { compute };
            let w = weights.tensor(key, b_dev, wdt)?;
            QLinear::build(w, qd, compute)
        };
        let norm = |key: &str| -> Result<Tensor, ModelError> {
            let w = weights.tensor(key, b_dev, if one_plus { DType::F32 } else { compute })?;
            if one_plus {
                w.add_scalar(1.0)
                    .and_then(|t| t.to_dtype(compute))
                    .map_err(|e| ModelError::Load(e.to_string()))
            } else {
                Ok(w)
            }
        };
        let host_f32 = |key: &str| -> Result<Vec<f32>, ModelError> {
            let t = weights.tensor(key, Device::Cpu, DType::F32)?;
            t.flatten_all()
                .and_then(|x| x.to_vec1::<f32>())
                .map_err(|e| ModelError::Load(e.to_string()))
        };

        // Эмбеддинги, уже упакованные в бандле: плотной копии там нет,
        // поэтому и читать её не пробуем, и квантовать заново незачем.
        let npu = matches!(device, Device::Npu(_));
        let embed_dev = if npu { Device::Cpu } else { device };
        let prequant_embed = weights
            .quant("model.embed_tokens.weight", embed_dev)
            .transpose()?;
        // Оффлоад блоков значит, что модель на карту не влезла: таблица
        // эмбеддингов тогда живёт в RAM (см. `embed_host`). Упакованную в
        // бандле таблицу на хосте не выбрать (gather кванта — только ядром),
        // она и так компактная — остаётся на карте.
        let embed_on_host = prequant_embed.is_none()
            && matches!(device, Device::Cuda(_))
            && block_device.is_some_and(|d| d.is_cpu());
        let embed_host = if embed_on_host {
            Some(weights.tensor("model.embed_tokens.weight", Device::Cpu, compute)?)
        } else {
            None
        };
        let mut embed_dense = match (&prequant_embed, embed_on_host) {
            (Some(_), _) | (None, true) => None,
            (None, false) => Some(weights.tensor("model.embed_tokens.weight", device, compute)?),
        };
        // SQ-таблица: gather читает её тем же ядром, что и блоки GGUF, а
        // связанная голова делит с ней блоб (`share`) — потому tied не помеха.
        let embed_sq = matches!(embed_dtype, DType::Sq { .. })
            && !embed_on_host
            && matches!(device, Device::Cuda(_))
            && cfg.hidden_size % 32 == 0;
        let embed_quant = if let Some(q) = prequant_embed {
            Some(q)
        } else if embed_sq
            || (embed_dtype == DType::MXFP8
                && !embed_on_host
                && !cfg.tie_word_embeddings
                && matches!(device, Device::Cuda(_))
                && cfg.hidden_size % 32 == 0)
        {
            let dense = embed_dense.as_ref().unwrap();
            let q = if embed_sq {
                dense.quantize_to(embed_dtype)
            } else {
                dense.quantize_to_mxfp8()
            }
            .map_err(|e| ModelError::Build(format!("quantize embed to {embed_dtype:?}: {e}")))?;
            embed_dense = None;
            if let Device::Cuda(o) = device {
                let _ = synaptix_core::memory::cuda_pool::hard_trim_all_pools_device(o);
            }
            Some(q)
        } else {
            None
        };
        let final_norm = norm("model.norm.weight")?
            .to_device(device)
            .map_err(|e| ModelError::Load(e.to_string()))?;
        let embed_norm = if cfg.embed_rms_norm {
            Some(
                Tensor::from_vec(vec![1.0_f32; cfg.hidden_size], vec![cfg.hidden_size], device)
                    .and_then(|t| t.to_dtype(compute))
                    .map_err(|e| ModelError::Load(e.to_string()))?,
            )
        } else {
            None
        };
        // lm_head: при tie_word_embeddings = embed (Dense, не квантуем — embed нужен
        // для gather). Иначе грузим lm_head.weight и квантуем по `lm_head_dtype`
        // (NVFP4 [vocab,hidden] %64==0 → GEMV; экономит 2.5GB→0.7GB чтения/токен).
        let lm_head = if npu && cfg.tie_word_embeddings && embed_quant.is_some() {
            let q = weights
                .quant("model.embed_tokens.weight", device)
                .ok_or_else(|| ModelError::Build("NPU: голова без квантованной таблицы".into()))??;
            QLinear::Quant(q)
        } else if cfg.tie_word_embeddings && embed_dense.is_none() && embed_quant.is_some() {
            // Эмбеддинг уже упакован (GGUF / бандл с квантованным
            // `embed_tokens`): голова — та же ручка на тот же блоб, ни копии,
            // ни повторного кванта. Форма [vocab, hidden] у него и так «как у
            // проекции».
            let q = embed_quant.as_ref().unwrap().share().map_err(|e| ModelError::Build(e.to_string()))?;
            QLinear::Quant(q)
        } else if cfg.tie_word_embeddings {
            // Голова связана с эмбеддингом, но КВАНТОВАТЬ её всё равно стоит:
            // плотная BF16-голова на словаре 262k — это 1.5 ГБ чтения на
            // КАЖДЫЙ токен декода (у Gemma-4 это была седьмая часть шага).
            // Плотный эмбеддинг остаётся для gather'а, квант живёт рядом
            // отдельной копией (NVFP4 — плюс 0.4 ГБ VRAM).
            let dense = match &embed_dense {
                Some(d) => d.clone(),
                // Таблица на хосте — голове нужна своя копия на карте.
                None if embed_on_host => weights.tensor(
                    "model.embed_tokens.weight",
                    device,
                    if lm_head_dtype.is_quantized() { DType::F16 } else { compute },
                )?,
                None => return Err(ModelError::Build("tied lm_head без embed".into())),
            };
            if lm_head_dtype.is_quantized() && quant_on_load(device) {
                let f16 = dense
                    .to_dtype(DType::F16)
                    .map_err(|e| ModelError::Build(e.to_string()))?;
                let q = QLinear::build(f16, lm_head_dtype, compute)?;
                if let Device::Cuda(o) = device {
                    let _ = synaptix_core::memory::cuda_pool::hard_trim_all_pools_device(o);
                }
                q
            } else {
                QLinear::build(dense, compute, compute)?
            }
        } else if let Some(prequant) = weights.quant("lm_head.weight", device) {
            // Голова уже упакована в бандле — берём как есть (с Адамаром при PTQ1_0).
            wrap_hadamard(prequant?)?
        } else {
            let ld = if quant_on_load(device) { lm_head_dtype } else { compute };
            let wdt = if ld.is_quantized() { DType::F16 } else { compute };
            let w = weights.tensor("lm_head.weight", device, wdt)?;
            QLinear::build(w, ld, compute)?
        };

        // Флеш-ядро bf16 умеет голову, кратную 128 и не шире 512; тайловый
        // быстрый путь — только 128/256. Профиль решается послойно: у Gemma-4
        // global-слои шире sliding-слоёв.
        let flash_ok = |hd: usize| cfg.simple_profile() || matches!(hd, 64 | 128 | 256 | 512);
        let lin = cfg.linear.as_ref();
        let q_scale = lin.map(|l| 1.0 / (l.key_head_dim as f32).sqrt()).unwrap_or(1.0);

        let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let key = |s: &str| format!("model.layers.{l}.{s}");
            let mixer = match cfg.layer_kind(l) {
                LayerKind::Full => {
                    let hd = cfg.head_dim_at(l);
                    let ones = |n: usize| -> Result<Tensor, ModelError> {
                        Tensor::from_vec(vec![1.0_f32; n], vec![n], b_dev)
                            .and_then(|t| t.to_dtype(compute))
                            .map_err(|e| ModelError::Load(e.to_string()))
                    };
                    let bias = |name: &str| -> Result<Option<Tensor>, ModelError> {
                        let k = key(name);
                        if !weights.contains(&k) {
                            return Ok(None);
                        }
                        weights.tensor(&k, b_dev, compute).map(Some)
                    };
                    // Слой с общим KV берёт ключи и значения у слоя-источника: в
                    // части чекпойнтов (улучшитель промпта LTX-2.5, Gemma 4 E2B)
                    // его собственных k/v-проекций и k_norm нет вовсе — на их
                    // место встают веса источника (в счёте не участвуют).
                    let kv_key = |s: &str| -> String {
                        match cfg.kv_source(l) {
                            Some(src) if !weights.contains(&key(s)) => format!("model.layers.{src}.{s}"),
                            _ => key(s),
                        }
                    };
                    Mixer::Full(FullAttn {
                        q_proj: qlin(&key("self_attn.q_proj.weight"), attn_w)?,
                        k_proj: qlin(&kv_key("self_attn.k_proj.weight"), attn_w)?,
                        v_proj: if cfg.k_eq_v_at(l) {
                            None
                        } else {
                            Some(qlin(&kv_key("self_attn.v_proj.weight"), attn_w)?)
                        },
                        o_proj: qlin(&key("self_attn.o_proj.weight"), attn_w)?,
                        q_bias: bias("self_attn.q_proj.bias")?,
                        k_bias: bias("self_attn.k_proj.bias")?,
                        v_bias: bias("self_attn.v_proj.bias")?,
                        q_norm: if cfg.qk_norm { Some(norm(&key("self_attn.q_norm.weight"))?) } else { None },
                        k_norm: if cfg.qk_norm { Some(norm(&kv_key("self_attn.k_norm.weight"))?) } else { None },
                        v_norm: if cfg.ext.as_ref().is_some_and(|e| e.v_rms_norm) { Some(ones(hd)?) } else { None },
                        num_heads: cfg.num_attention_heads,
                        num_kv_heads: cfg.kv_heads_at(l),
                        head_dim: hd,
                        rotary_dim: cfg.rope_for(l).rotary_dim,
                        attn_output_gate: cfg.attn_output_gate,
                        attn_scale: cfg.attn_scale,
                        rms_eps: eps,
                        use_flash: flash_ok(hd),
                        sliding_window: cfg.window_for(l),
                        kv_shared: cfg.kv_source(l).is_some(),
                        head_gate: if cfg.head_gate() { Some(qlin(&key("self_attn.head_gate.weight"), attn_w)?) } else { None },
                    })
                }
                LayerKind::ShortConv => {
                    let k = cfg.ext.as_ref().map_or(3, |e| e.short_conv_kernel).max(2);
                    let hid = cfg.hidden_size;
                    // [H, 1, k] → отвод j: [1, 1, H]
                    let w = host_f32(&key("short_conv.conv.weight"))?;
                    let taps = (0..k)
                        .map(|j| {
                            let col: Vec<f32> = (0..hid).map(|c| w[c * k + j]).collect();
                            Tensor::from_vec(col, vec![1usize, 1, hid], Device::Cpu)
                                .and_then(|t| t.to_dtype(compute))
                                .and_then(|t| t.to_device(b_dev))
                                .map_err(|e| ModelError::Load(e.to_string()))
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    let taps_all = Tensor::cat(&taps.iter().collect::<Vec<_>>(), 1).map_err(|e| ModelError::Load(e.to_string()))?;
                    let taps_host: Vec<f32> = (0..k).flat_map(|j| (0..hid).map(move |c| (j, c))).map(|(j, c)| w[c * k + j]).collect();
                    Mixer::Conv(ShortConv {
                        taps_host: std::sync::Arc::new(taps_host),
                        in_proj: qlin(&key("short_conv.in_proj.weight"), attn_w)?,
                        out_proj: qlin(&key("short_conv.out_proj.weight"), attn_w)?,
                        taps,
                        taps_all,
                        k,
                        hidden: hid,
                    })
                }
                LayerKind::Linear => {
                    let lc = lin.ok_or_else(|| ModelError::Build("linear layer без LinearAttnConfig".into()))?;
                    let conv_w = host_f32(&key("linear_attn.conv1d.weight"))?;
                    let a_log = host_f32(&key("linear_attn.A_log"))?;
                    let dt_bias = host_f32(&key("linear_attn.dt_bias"))?;
                    let norm_weight = weights.tensor(&key("linear_attn.norm.weight"), device, compute)?;
                    let (conv_dim, ck, nv) = (lc.conv_dim(), lc.conv_kernel, lc.num_value_heads);
                    // Device-зеркала весов для CUDA-graph decode (F16/BF16 и F32). На CPU не нужны.
                    let dev_dt = if compute == DType::BF16 { DType::BF16 } else { DType::F16 };
                    let (conv_w_dev, a_log_dev, dt_bias_dev, norm_w_f16) = if device.is_cpu() {
                        (None, None, None, None)
                    } else {
                        (
                            Some(Tensor::from_vec(conv_w.clone(), vec![conv_dim, ck], device).coerr()?
                                .to_dtype(dev_dt).coerr()?),
                            Some(Tensor::from_vec(a_log.clone(), vec![nv], device).coerr()?),
                            Some(Tensor::from_vec(dt_bias.clone(), vec![nv], device).coerr()?),
                            Some(norm_weight.to_dtype(dev_dt).coerr()?),
                        )
                    };
                    Mixer::Linear(LinearAttn {
                        in_proj_qkv: qlin(&key("linear_attn.in_proj_qkv.weight"), attn_w)?,
                        in_proj_a: qlin(&key("linear_attn.in_proj_a.weight"), attn_w)?,
                        in_proj_b: qlin(&key("linear_attn.in_proj_b.weight"), attn_w)?,
                        in_proj_z: qlin(&key("linear_attn.in_proj_z.weight"), attn_w)?,
                        out_proj: qlin(&key("linear_attn.out_proj.weight"), attn_w)?,
                        conv_w,
                        a_log,
                        dt_bias,
                        norm_weight,
                        num_k_heads: lc.num_key_heads,
                        num_v_heads: lc.num_value_heads,
                        dk: lc.key_head_dim,
                        dv: lc.value_head_dim,
                        conv_k: lc.conv_kernel,
                        key_dim: lc.key_dim(),
                        value_dim: lc.value_dim(),
                        conv_dim: lc.conv_dim(),
                        q_scale,
                        rms_eps: eps,
                        conv_w_dev,
                        a_log_dev,
                        dt_bias_dev,
                        norm_w_f16,
                    })
                }
            };
            let (post_attn_key, pre_mlp_key, post_mlp_key) = if cfg.sandwich_norms {
                (
                    Some("post_attention_layernorm.weight"),
                    "pre_feedforward_layernorm.weight",
                    Some("post_feedforward_layernorm.weight"),
                )
            } else {
                (None, "post_attention_layernorm.weight", None)
            };
            let mlp = match cfg.moe_ffn_at(l) {
                // Qwen-MoE: роутер, стопки экспертов и shared-эксперт под
                // `model.layers.N.mlp` — вместо плотного MLP.
                Some(spec) => {
                    let mcfg = crate::moe::MoeConfig {
                        hidden_size: cfg.hidden_size,
                        moe_intermediate_size: spec.moe_intermediate_size,
                        num_experts: spec.num_experts,
                        num_experts_per_tok: spec.num_experts_per_tok,
                        shared_intermediate_size: spec.shared_expert_intermediate_size,
                        norm_topk_prob: spec.norm_topk_prob,
                        chunk: crate::moe::prefill_chunk_tokens(2048),
                        skip_below: 0.0,
                        router_key: None,
                        per_expert_scale: None,
                        activation: cfg.activation,
                        ext: crate::moe::MoeExt { shared_ungated: spec.shared_ungated, ..Default::default() },
                    };
                    let prefix = format!("model.layers.{l}.mlp");
                    Ffn::Moe(match &expert_cache {
                        Some(cache) => load_offloaded_moe(&prefix, mcfg, cache, l)?,
                        None => crate::moe::MoeFfn::load(weights, &prefix, mcfg, device, compute, mlp_w)?,
                    })
                }
                None => Ffn::Dense(Mlp {
                    gate_proj: qlin(&key("mlp.gate_proj.weight"), mlp_w)?,
                    up_proj: qlin(&key("mlp.up_proj.weight"), mlp_w)?,
                    down_proj: qlin(&key("mlp.down_proj.weight"), mlp_w)?,
                    activation: cfg.activation,
                    calib_prefix: weights.source_key(&key("mlp")).into(),
                }),
            };
            // MoE-ветка: свои нормы, свой роутер. Множитель роутера
            // (`router.scale · hidden^-1/2`) сворачивается в вес нормы — в HF
            // норма роутера идёт без веса, а результат домножается отдельно.
            let moe = match cfg.moe_branch() {
                None => None,
                Some(mb) => {
                    let root = weights.tensor(&key("router.scale"), b_dev, DType::F32)?;
                    let router_norm = root
                        .mul_scalar(1.0 / (cfg.hidden_size as f32).sqrt())
                        .and_then(|t| t.to_dtype(compute))
                        .map_err(|e| ModelError::Load(e.to_string()))?;
                    let per_expert_scale = weights
                        .tensor(&key("router.per_expert_scale"), Device::Cpu, DType::F32)?
                        .flatten_all()
                        .and_then(|t| t.to_vec1::<f32>())
                        .map_err(|e| ModelError::Load(e.to_string()))?;
                    let mcfg = crate::moe::MoeConfig {
                        hidden_size: cfg.hidden_size,
                        moe_intermediate_size: mb.moe_intermediate_size,
                        num_experts: mb.num_experts,
                        num_experts_per_tok: mb.num_experts_per_tok,
                        shared_intermediate_size: 0,
                        norm_topk_prob: true,
                        chunk: crate::moe::prefill_chunk_tokens(2048),
                        skip_below: 0.0,
                        router_key: Some("router.proj.weight".into()),
                        per_expert_scale: Some(per_expert_scale),
                        activation: cfg.activation,
                        ext: Default::default(),
                    };
                    let prefix = format!("model.layers.{l}");
                    let ffn = match &expert_cache {
                        Some(cache) => load_offloaded_moe(&prefix, mcfg, cache, l)?,
                        None => crate::moe::MoeFfn::load(weights, &prefix, mcfg, device, compute, mlp_w)?,
                    };
                    Some(MoeSide {
                        router_norm,
                        pre_norm: norm(&key("pre_feedforward_layernorm_2.weight"))?,
                        post_dense: norm(&key("post_feedforward_layernorm_1.weight"))?,
                        post_moe: norm(&key("post_feedforward_layernorm_2.weight"))?,
                        ffn,
                    })
                }
            };
            let layer_scalar = if cfg.ext.as_ref().is_some_and(|e| e.layer_scalar) {
                let v = weights.tensor(&key("layer_scalar"), Device::Cpu, DType::F32)?;
                Some(
                    v.flatten_all()
                        .and_then(|t| t.to_vec1::<f32>())
                        .map_err(|e| ModelError::Load(e.to_string()))?
                        .first()
                        .copied()
                        .unwrap_or(1.0),
                )
            } else {
                None
            };
            let ple = if cfg.ple_dim() > 0 {
                Some(BlockPle {
                    gate: qlin(&key("per_layer_input_gate.weight"), mlp_w)?,
                    proj: qlin(&key("per_layer_projection.weight"), mlp_w)?,
                    post_norm: norm(&key("post_per_layer_input_norm.weight"))?,
                })
            } else {
                None
            };
            blocks.push(Block {
                pre_attn_norm: norm(&key("input_layernorm.weight"))?,
                post_attn_norm: match post_attn_key {
                    Some(k) => Some(norm(&key(k))?),
                    None => None,
                },
                pre_mlp_norm: norm(&key(pre_mlp_key))?,
                post_mlp_norm: match post_mlp_key {
                    Some(k) => Some(norm(&key(k))?),
                    None => None,
                },
                mixer,
                mlp,
                moe,
                layer_scalar,
                ple,
                rms_eps: eps,
                post_eps: cfg.post_norm_eps.unwrap_or(eps),
            });
        }
        let model_ple = if cfg.ple_dim() > 0 {
            let rows = weights
                .rows("model.embed_tokens_per_layer.weight")
                .ok_or_else(|| ModelError::Build("PLE: источник весов не отдаёт строки таблицы".into()))??;
            Some(ModelPle {
                rows,
                model_proj: qlin("model.per_layer_model_projection.weight", mlp_w)?.to_device(device)?,
                proj_norm: norm("model.per_layer_projection_norm.weight")?
                    .to_device(device)
                    .map_err(|e| ModelError::Load(e.to_string()))?,
                dim: cfg.ple_dim(),
                layers: cfg.num_hidden_layers,
            })
        } else {
            None
        };

        let rope_capacity = rope_capacity.max(1);
        let build_rope = |spec: &crate::config::RopeSpec| -> Result<RopeCache, ModelError> {
            if spec.rotary_dim == 0 {
                return RopeCache::new(2, 1, 10_000.0, device)
                    .map_err(|e| ModelError::Build(e.to_string()));
            }
            match &spec.scaled_freqs {
                Some(freqs) => RopeCache::with_scaled_freqs_mscale(spec.rotary_dim, rope_capacity, spec.theta, freqs, spec.mscale, device),
                None => RopeCache::new(spec.rotary_dim, rope_capacity, spec.theta, device),
            }
            .map_err(|e| ModelError::Build(e.to_string()))
        };
        let n_blocks = blocks.len();
        let rope_global = build_rope(&cfg.rope_global)?;
        let rope_local = match &cfg.rope_local {
            Some(s) => Some(build_rope(s)?),
            None => None,
        };

        let embed_hadamard = hadamard_cfg.as_ref().and_then(|(bs, signs, inv_emb)| {
            if *inv_emb && embed_quant.is_some() {
                Some((*bs, signs.get(&cfg.hidden_size).cloned()))
            } else {
                None
            }
        });

        Ok(Self {
            config: cfg.clone(),
            device,
            dtype: compute,
            kv_dtype: compute,
            embed: embed_dense,
            embed_q: embed_quant,
            embed_hadamard,
            embed_host,
            embed_norm,
            final_norm,
            lm_head,
            blocks,
            rope_global,
            rope_local,
            rope_capacity,
            embed_scale: cfg.embed_scale,
            resident_blocks: if b_dev != device { 0 } else { n_blocks },
            mapped: vec![false; n_blocks],
            embed_mapped: false,
            resident_live: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(if b_dev != device { 0 } else { n_blocks as u64 })),
            instance_id: {
                static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
                NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            },
            weights_gen: 0,
            lora: lora::LoraState::default(),
            lora_gen: 0,
            expert_cache,
            host_mirror: host_mirror.inspect(|g| g.resume()),
            placement,
            ple: model_ple,
            ple_cur: std::sync::Mutex::new(None),
            deepstack: std::sync::Mutex::new(None),
        })
    }

    /// Сколько блоков у модели.
    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    /// Средний вес блока в байтах — единица планирования частичного
    /// оффлоада. Блоки бывают разными (полное и линейное внимание, MLP в
    /// MXFP8 у «чувствительных» слоёв против NVFP4 у прочих), поэтому не по
    /// первому.
    pub fn block_bytes(&self) -> usize {
        if self.blocks.is_empty() {
            return 0;
        }
        self.blocks.iter().map(Block::bytes).sum::<usize>() / self.blocks.len()
    }

    /// Самый тяжёлый блок: под столько на карте нужен буфер подвоза.
    pub fn block_bytes_max(&self) -> usize {
        self.blocks.iter().map(Block::bytes).max().unwrap_or(0)
    }

    /// Сколько блоков сейчас живёт на устройстве.
    fn set_resident(&mut self, n: usize) {
        self.resident_blocks = n;
        self.resident_live.store(n as u64, std::sync::atomic::Ordering::Relaxed);
    }

    /// Слои на карте / на хосте для виджетов службы (живой счётчик).
    pub fn layer_probe(&self) -> crate::placement::LayerProbe {
        crate::placement::LayerProbe { total: self.blocks.len() as u32, resident: self.resident_live.clone() }
    }

    pub fn resident_blocks(&self) -> usize {
        self.resident_blocks
    }

    /// Вся модель на устройстве — обычный резидентный путь. При частичном
    /// оффлоаде CUDA-графы недоступны: адреса весов меняются каждый ход.
    pub fn blocks_all_resident(&self) -> bool {
        self.resident_blocks >= self.blocks.len() || self.blocks.iter().all(|b| b.on_device(self.device))
    }

    /// Таблицу эмбеддингов — в закреплённую RAM (zero-copy): шаг читает из неё
    /// одну-две строки, по шине это микросекунды, а видеопамять освобождается
    /// на всю таблицу (Qwen3.8-27B — 1.27 ГБ, четыре-пять блоков хвоста).
    /// Таблица остаётся «на устройстве» — графы и выбор строк ядром те же.
    /// `false` — переносить нечего (уже там, связана с головой, не CUDA).
    pub fn map_embeddings(&mut self) -> bool {
        let dev = self.device;
        if self.embed_mapped || !matches!(dev, Device::Cuda(_)) || self.config.tie_word_embeddings || !tail_mapped() {
            return false;
        }
        let _g = synaptix_core::memory::host_mapped::HostMappedGuard::new();
        let mut moved = false;
        if let Some(q) = &self.embed_q {
            match q.to_device(Device::Cpu).and_then(|h| h.to_device(dev)) {
                Ok(m) => {
                    self.embed_q = Some(m);
                    moved = true;
                }
                Err(e) => eprintln!("[llm] таблица эмбеддингов не ушла в закреплённую RAM: {e}"),
            }
        } else if let Some(t) = &self.embed {
            match t.to_device(Device::Cpu).and_then(|h| h.to_device(dev)) {
                Ok(m) => {
                    self.embed = Some(m);
                    moved = true;
                }
                Err(e) => eprintln!("[llm] таблица эмбеддингов не ушла в закреплённую RAM: {e}"),
            }
        }
        if moved {
            self.embed_mapped = true;
            self.weights_gen += 1;
        }
        moved
    }

    /// Сколько блоков читается из закреплённой RAM (zero-copy хвост).
    pub fn mapped_blocks(&self) -> usize {
        self.mapped.iter().filter(|m| **m).count()
    }

    /// Модели целиком на карте не хватило памяти на ход (длинный префилл):
    /// эксперты MoE уходят в RAM — лениво из бандла через закреплённое
    /// зеркало, на карте остаётся кэш, который сам подстраивается под фазу
    /// (`fit_expert_cache`). Блоки, KV и сессии те же. `false` — переводить
    /// нечего (эксперты уже в RAM, нет экспертов или источник не бандл).
    pub fn offload_experts(&mut self, weights: &dyn WeightSource) -> Result<bool, ModelError> {
        let Device::Cuda(ord) = self.device else { return Ok(false) };
        if self.expert_cache.is_some() {
            return Ok(false);
        }
        let any_resident = self.blocks.iter().any(|b| {
            b.mlp.moe().is_some_and(|m| m.experts_resident()) || b.moe.as_ref().is_some_and(|s| s.ffn.experts_resident())
        });
        if !any_resident {
            return Ok(false);
        }
        let Some(stacks) = expert_stacks_for(&self.config, weights) else { return Ok(false) };
        let cache = crate::moe::ExpertCache::new(self.device, 64usize << 30);
        cache.set_capacity(crate::moe::MIN_CACHE_BYTES);
        let source: std::sync::Arc<dyn crate::moe::ExpertSource> =
            std::sync::Arc::new(crate::expert_mirror::BundleExperts::new(stacks.clone()));
        let mut moved = 0usize;
        for (l, b) in self.blocks.iter_mut().enumerate() {
            if !crate::expert_mirror::has_lazy_stacks(&*stacks, l) {
                continue;
            }
            if let Ffn::Moe(m) = &mut b.mlp {
                if m.experts_resident() {
                    m.make_lazy(cache.clone(), l, source.clone());
                    moved += 1;
                }
            }
            if let Some(side) = &mut b.moe {
                if side.ffn.experts_resident() {
                    side.ffn.make_lazy(cache.clone(), l, source.clone());
                    moved += 1;
                }
            }
        }
        let _ = synaptix_core::device::cuda::synchronize_all(ord);
        let _ = synaptix_core::memory::cuda_pool::hard_trim_all_pools_device(ord);
        let mirror = crate::expert_mirror::host_mirror(&crate::expert_mirror::mirror_ranges(&*stacks, self.device), "llm");
        if let Some(g) = &mirror {
            g.0.resume();
        }
        eprintln!(
            "[llm] эксперты {moved} слоёв ушли с карты в RAM{} — место под ход",
            if mirror.is_some() { " (закреплённое зеркало)" } else { "" }
        );
        if let Some(live) = self.placement.as_ref().and_then(|p| p.live.as_ref()) {
            live.set_offloaded(cache.clone(), mirror.as_ref().map(|(_, b)| *b as u64));
        }
        self.expert_cache = Some(cache);
        self.host_mirror = mirror.map(|(g, _)| g);
        self.weights_gen = self.weights_gen.wrapping_add(1);
        Ok(moved > 0)
    }

    /// Оставить на устройстве первые `resident` блоков, остальные отправить на
    /// хост. Блоки переезжают по одному, поэтому пик памяти — один блок сверх
    /// уже резидентных.
    ///
    /// Возвращает, сколько блоков в итоге резидентно: если перевозка упёрлась
    /// в память, останавливаемся на достигнутом, а не роняем загрузку.
    /// Включить у MoE-слоёв с экспертами в RAM декод без синхронизации с хостом
    /// (zero-copy, см. `moe_zc`): выбор экспертов и счёт — на карте, промахи
    /// слотов читаются ядром прямо из закреплённого зеркала. `slots` — слотов
    /// VRAM на слой. Возвращает пул (его держит вызывающий) или `None`, если
    /// экспертов в RAM нет или зеркала нет. Точность счёта не меняется.
    pub fn attach_zc(&mut self, slots: usize) -> Option<std::sync::Arc<crate::moe_zc::ZcPool>> {
        if self.expert_cache.is_none() || self.host_mirror.is_none() {
            return None;
        }
        let pool = crate::moe_zc::ZcPool::new(self.device);
        pool.set_min_slots(slots.clamp(1, 16));
        let mut n = 0usize;
        for b in self.blocks.iter_mut() {
            if let Ffn::Moe(m) = &mut b.mlp {
                if m.offloaded() {
                    m.attach_zc(pool.clone());
                    n += 1;
                }
            }
        }
        if n == 0 {
            return None;
        }
        pool.set_slots_per_layer(slots);
        self.weights_gen = self.weights_gen.wrapping_add(1);
        Some(pool)
    }

    /// Отпустить слоты zero-copy (их VRAM нужна другому этапу — длинному
    /// префиллу, кодеку); на следующем декоде слои соберутся заново.
    pub fn zc_release(&self) {
        for b in &self.blocks {
            if let Ffn::Moe(m) = &b.mlp {
                m.zc_release();
            }
        }
        if let Device::Cuda(ord) = self.device {
            let _ = synaptix_core::device::cuda::synchronize_all(ord);
        }
    }

    /// Статистика zero-copy по слоям: (попаданий в слоты, чтений из RAM, слотов).
    pub fn zc_stats(&self) -> (u64, u64, usize) {
        let mut acc = (0u64, 0u64, 0usize);
        for b in &self.blocks {
            if let Ffn::Moe(m) = &b.mlp {
                if let Some((h, p, s)) = m.zc_stats() {
                    acc = (acc.0 + h, acc.1 + p, acc.2 + s);
                }
            }
        }
        acc
    }

    /// Все ли MoE-слои без резидентного device-пути собрали таблицы zero-copy
    /// (и не включены хостовые флаги отладки): шаг декода целиком на карте и
    /// годится для захвата CUDA-графом.
    pub fn zc_all_built(&self) -> bool {
        if crate::moe::MoeFfn::zc_host_flags() {
            return false;
        }
        self.blocks.iter().all(|b| {
            let mlp_ok = match &b.mlp {
                Ffn::Moe(m) if !m.dev_path_ready() => m.zc_built(),
                _ => true,
            };
            let side_ok = match &b.moe {
                Some(s) if !s.ffn.dev_path_ready() => s.ffn.zc_built(),
                _ => true,
            };
            mlp_ok && side_ok
        })
    }

    /// Урезать плотную `lm_head` до указанных диапазонов строк `(начало, длина)`:
    /// освобождает неиспользуемую часть словаря в VRAM и ускоряет голову
    /// (у Drama 3 нужны только 4097 строк из 252 288). `false` — голова квантована.
    pub fn slice_lm_head(&mut self, ranges: &[(usize, usize)]) -> Result<bool, ModelError> {
        let QLinear::Dense(lin) = &self.lm_head else { return Ok(false) };
        let w = lin.weight();
        let mut parts = Vec::with_capacity(ranges.len());
        for &(start, len) in ranges {
            parts.push(w.narrow(0, start, len).coerr()?.contiguous().coerr()?);
        }
        let refs: Vec<&Tensor> = parts.iter().collect();
        let sliced = Tensor::cat(&refs, 0).coerr()?.contiguous().coerr()?;
        self.lm_head = QLinear::Dense(
            synaptix_nn::linear::Linear::new(sliced, None)
                .map_err(|e| ModelError::Build(e.to_string()))?,
        );
        self.weights_gen = self.weights_gen.wrapping_add(1);
        if let Device::Cuda(ord) = self.device {
            let _ = synaptix_core::device::cuda::trim_weights_pool(ord);
            let _ = synaptix_core::device::cuda::trim_activations_pool(ord);
        }
        Ok(true)
    }

    /// Очистить кэш экспертов (при переходе на zero-copy освобождает VRAM).
    pub fn clear_expert_cache(&self) {
        if let Some(cache) = &self.expert_cache {
            cache.clear();
            if let Device::Cuda(ord) = self.device {
                let _ = synaptix_core::device::cuda::trim_experts_pool(ord);
            }
        }
    }

    /// Ключ годности захваченного графа: тот же экземпляр модели и те же
    /// адреса весов.
    pub fn graph_weights_key(&self) -> (u64, u64) {
        (self.instance_id, self.weights_gen)
    }

    pub fn set_block_residency(&mut self, resident: usize) -> usize {
        // Блоки переезжают — адреса весов в захваченных графах устаревают.
        self.weights_gen += 1;
        let want = resident.min(self.blocks.len());
        let dev = self.device;
        let map = tail_mapped() && matches!(dev, Device::Cuda(_));
        // Сначала выселяем лишние — так освобождается место под въезд.
        // `host_from` — граница, начиная с которой блоки действительно не
        // занимают видеопамять. Не уехавший блок остаётся на карте, и
        // записывать его в нерезидентные нельзя: forward стримил бы то, что и
        // так лежит на устройстве, а вызывающий считал бы освободившейся
        // память, которая не освободилась.
        let mut host_from = self.blocks.len();
        for idx in (want..self.blocks.len()).rev() {
            if self.mapped[idx] {
                if map {
                    host_from = idx;
                    continue;
                }
                // Режим сменился: из закреплённой RAM — в обычную.
                match self.blocks[idx].to_device(Device::Cpu) {
                    Ok(b) => {
                        self.blocks[idx] = b;
                        self.mapped[idx] = false;
                        host_from = idx;
                        continue;
                    }
                    Err(e) => {
                        eprintln!("[llm] блок {idx} не ушёл из закреплённой RAM ({e})");
                        break;
                    }
                }
            }
            if self.blocks[idx].on_device(dev) {
                match self.blocks[idx].to_device(Device::Cpu) {
                    Ok(b) => self.blocks[idx] = b,
                    Err(e) => {
                        eprintln!("[llm] блок {idx} не уехал на хост ({e}) — остаётся на карте");
                        break;
                    }
                }
            }
            if map {
                // Zero-copy: веса — в закреплённую RAM под видом буферов
                // устройства; ядра читают их по шине, адреса постоянны.
                let _g = synaptix_core::memory::host_mapped::HostMappedGuard::new();
                match self.blocks[idx].to_device(dev) {
                    Ok(b) => {
                        self.blocks[idx] = b;
                        self.mapped[idx] = true;
                    }
                    Err(e) => eprintln!("[llm] блок {idx} не закрепился в RAM ({e}) — стримится"),
                }
            }
            host_from = idx;
        }
        for idx in 0..want {
            if self.mapped[idx] {
                match self.blocks[idx].to_device(Device::Cpu) {
                    Ok(b) => {
                        self.blocks[idx] = b;
                        self.mapped[idx] = false;
                    }
                    Err(e) => {
                        eprintln!("[llm] блок {idx} не ушёл из закреплённой RAM ({e})");
                        self.set_resident(idx);
                        return idx;
                    }
                }
            }
            if self.blocks[idx].on_device(dev) {
                continue;
            }
            match self.blocks[idx].to_device(dev) {
                Ok(b) => self.blocks[idx] = b,
                Err(e) => {
                    eprintln!("[llm] блок {idx} не въехал на карту ({e}) — остаток стримим");
                    if map {
                        let _g = synaptix_core::memory::host_mapped::HostMappedGuard::new();
                        if let Ok(b) = self.blocks[idx].to_device(dev) {
                            self.blocks[idx] = b;
                            self.mapped[idx] = true;
                        }
                    }
                    self.set_resident(idx);
                    return idx;
                }
            }
        }
        let got = want.max(host_from);
        self.set_resident(got);
        got
    }

    /// Проход по блокам по порядку: резидентные отдаются как есть,
    /// нерезидентные приезжают с хоста, а следующий за ними префетчится на
    /// loader-стриме параллельно текущему шагу (pinned-H2D, как DiT-блоки LTX).
    /// Пойдёт ли проход на `tokens` токенов со стримом хвостовых блоков.
    /// Блоки в обычной RAM стримятся всегда. Блоки в закреплённой RAM
    /// (zero-copy) короткий проход — декод, сверка MTP — читает напрямую: вес
    /// читается один раз за проход, и шина тут не хуже копии. Длинный кусок
    /// префилла перечитывает вес по плиткам много раз — ему блок выгоднее
    /// один раз привезти на карту (замер 83К: 1005 ток/с напрямую против
    /// 2034 со стримом).
    fn streams_blocks(&self, tokens: usize) -> bool {
        let dev = self.device;
        self.blocks.iter().zip(&self.mapped).any(|(b, m)| !b.on_device(dev) || (*m && tokens > TAIL_DIRECT_MAX))
    }

    fn for_each_block<F>(&self, dev: Device, tokens: usize, mut body: F) -> Result<(), ModelError>
    where
        F: FnMut(usize, &Block) -> Result<(), ModelError>,
    {
        let n = self.blocks.len();
        if !self.streams_blocks(tokens) || !matches!(dev, Device::Cuda(_)) {
            for (idx, blk) in self.blocks.iter().enumerate() {
                body(idx, blk)?;
            }
            return Ok(());
        }
        let ord = if let Device::Cuda(o) = dev { o } else { 0 };
        synaptix_core::device::cuda::set_offload_pinned(true);
        let ls = synaptix_core::device::cuda::loader_stream(ord)
            .map_err(|e| ModelError::Forward(e.to_string()))?;
        let first_streamed = self.resident_blocks;
        // Первый нерезидентный блок везём заранее — дальше каждый следующий
        // едет во время счёта предыдущего.
        // Блок из закреплённой RAM «на устройстве» уже числится — копию в
        // видеопамять просим явно.
        let _vram = synaptix_core::memory::host_mapped::VramCopyGuard::new();
        let mut staged: Option<Block> = if first_streamed < n {
            Some(self.blocks[first_streamed].to_device(dev)?)
        } else {
            None
        };
        let mut result = Ok(());
        for idx in 0..n {
            if idx < first_streamed {
                if let Err(e) = body(idx, &self.blocks[idx]) {
                    result = Err(e);
                    break;
                }
                continue;
            }
            let cur = match staged.take() {
                Some(b) => b,
                None => self.blocks[idx].to_device(dev)?,
            };
            let lsc = ls.clone();
            let next: Result<Option<Block>, ModelError> = std::thread::scope(
                |sp| -> Result<Option<Block>, ModelError> {
                    let h = if idx + 1 < n {
                        Some(sp.spawn(move || -> Result<Block, ModelError> {
                            synaptix_core::device::cuda::set_alloc_stream(Some(lsc.clone()));
                            synaptix_core::device::cuda::set_offload_pinned(true);
                            let _vram = synaptix_core::memory::host_mapped::VramCopyGuard::new();
                            let r = self.blocks[idx + 1].to_device(dev);
                            let _ = lsc.synchronize();
                            synaptix_core::device::cuda::set_offload_pinned(false);
                            synaptix_core::device::cuda::set_alloc_stream(None);
                            r
                        }))
                    } else {
                        None
                    };
                    let step = body(idx, &cur);
                    let prefetched = match h {
                        Some(h) => Some(h.join().map_err(|_| {
                            ModelError::Forward("llm prefetch thread panicked".into())
                        })??),
                        None => None,
                    };
                    step?;
                    Ok(prefetched)
                },
            );
            // Стримящийся блок умирает здесь, но его буферы (в том числе
            // перемешанные копии весов, которые первое умножение кладёт в
            // default-пул) освобождаются `cuMemFreeAsync` В ХВОСТЕ очереди
            // compute-стрима — за всеми ядрами чанка. Пока очередь не дошла
            // до освобождения, пул считает память занятой, и следующий блок
            // берёт новые сегменты: на префилле 77k токенов default-пул так
            // разрастался до 5 ГБ «свободных, но недоступных» и ронял ход
            // OOM'ом (07.09.2026, qwen3.8-27b, 58/64 на карте). Синк перед
            // сбросом заставляет освобождение выполниться сразу, и память
            // уходит под следующий блок; стоимость — один синк на блок.
            if let Ok(cs) = synaptix_core::device::cuda::default_stream(ord) {
                let _ = cs.synchronize();
            }
            drop(cur);
            match next {
                Ok(nb) => staged = nb,
                Err(e) => {
                    result = Err(e);
                    break;
                }
            }
        }
        synaptix_core::device::cuda::set_offload_pinned(false);
        result
    }

    pub fn with_kv_cache_dtype(mut self, kv_dtype: DType) -> Self {
        self.kv_dtype = kv_dtype;
        self
    }

    fn rope_at(&self, idx: usize) -> &RopeCache {
        if self.config.is_global_layer(idx) {
            &self.rope_global
        } else {
            self.rope_local.as_ref().unwrap_or(&self.rope_global)
        }
    }

    pub fn rope_capacity(&self) -> usize {
        self.rope_capacity
    }

    pub fn rope_local(&self) -> Option<&RopeCache> {
        self.rope_local.as_ref()
    }

    pub fn kv_bytes_per_token(&self) -> usize {
        let c = &self.config;
        let elem = (self.dtype.size_in_bits() / 8).max(1);
        let dense = |l: usize| 2 * c.kv_heads_at(l) * c.head_dim_at(l) * elem;
        let quant_mx = |l: usize| {
            let hd = c.head_dim_at(l);
            2 * c.kv_heads_at(l) * (hd + hd.div_ceil(32))
        };
        let quant_nvfp4 = |l: usize| {
            let hd = c.head_dim_at(l);
            2 * c.kv_heads_at(l) * (hd / 2 + hd / 16)
        };
        let ring_ok = self.ring_kv_ok();
        (0..self.blocks.len())
            .filter(|l| matches!(c.layer_kind(*l), LayerKind::Full))
            .map(|l| {
                if ring_ok && c.window_for(l).is_some() {
                    0
                } else if self.layer_kv_nvfp4(l) {
                    quant_nvfp4(l)
                } else if self.layer_kv_mxfp8(l) {
                    quant_mx(l)
                } else {
                    dense(l)
                }
            })
            .sum()
    }

    /// VRAM под те KV-слои, чей размер НЕ зависит от длины контекста:
    /// sliding-слои на ring-KV держат окно `w + RING_SLACK` и с ростом
    /// контекста не растут (в [`Self::kv_bytes_per_token`] их ставка = 0).
    /// Полный размер кэша ≈ `kv_fixed_bytes(batch, max_seq) + ctx *
    /// kv_bytes_per_token()`. Без ring-KV (CPU, hd≠128) — 0: там все слои
    /// считаются на токен.
    pub fn kv_fixed_bytes(&self, batch: usize, max_seq: usize) -> usize {
        if !self.ring_kv_ok() {
            return 0;
        }
        let c = &self.config;
        let elem = (self.dtype.size_in_bits() / 8).max(1);
        (0..self.blocks.len())
            .filter(|l| matches!(c.layer_kind(*l), LayerKind::Full))
            .filter_map(|l| c.window_for(l).map(|w| (l, w)))
            .map(|(l, w)| {
                2 * batch
                    * c.kv_heads_at(l)
                    * max_seq.min(w + RING_SLACK)
                    * c.head_dim_at(l)
                    * elem
            })
            .sum()
    }

    /// Держится ли KV слоя `l` в MXFP8. Квантованный кэш умеет читать только
    /// `flash_attention_mxfp8kv` (causal, без окна), поэтому MXFP8 достаётся
    /// строго слоям, которые по этому ядру и пойдут: full-attention (без
    /// sliding-окна) и с включённым flash. Остальные слои — плотный
    /// compute-dtype: иначе `kv_append` получил бы BF16-источник на
    /// MXFP8-буфер и падал с «dtype mismatch src/dst».
    fn layer_kv_mxfp8(&self, l: usize) -> bool {
        match self.blocks.get(l).map(|b| &b.mixer) {
            Some(Mixer::Full(fa)) => self.block_kv_mxfp8(fa),
            _ => false,
        }
    }

    /// Держит ли слой полного внимания KV в MXFP8 (то же правило, что
    /// [`Self::layer_kv_mxfp8`], по самому слою).
    fn block_kv_mxfp8(&self, fa: &FullAttn) -> bool {
        self.kv_dtype == DType::MXFP8 && matches!(fa.head_dim, 128 | 256) && fa.use_flash && fa.sliding_window.is_none()
    }

    fn layer_kv_nvfp4(&self, l: usize) -> bool {
        match self.blocks.get(l).map(|b| &b.mixer) {
            Some(Mixer::Full(fa)) => self.block_kv_nvfp4(fa),
            _ => false,
        }
    }

    fn block_kv_nvfp4(&self, fa: &FullAttn) -> bool {
        self.kv_dtype == DType::NVFP4
            && fa.head_dim == 128
            && fa.use_flash
            && fa.sliding_window.is_none()
            && matches!(self.device, Device::Cuda(_))
    }

    fn block_kv_fmt(&self, fa: &FullAttn) -> u8 {
        if self.block_kv_nvfp4(fa) {
            2
        } else if self.block_kv_mxfp8(fa) {
            1
        } else {
            0
        }
    }

    /// Кольцевой KV у sliding-слоёв: буфер размером с окно вместо буфера на
    /// весь контекст. Ограничение по голове — от device-ядра окна
    /// (`flash_splitq_*_win_dev`, HD 128 либо 256); на голове 256 это Gemma-3
    /// и sliding-слои Gemma-4, где иначе кэш растёт вдесятеро.
    fn ring_kv_ok(&self) -> bool {
        matches!(self.device, Device::Cuda(_))
            && matches!(self.config.head_dim, 128 | 256)
            && matches!(self.dtype, DType::F16 | DType::BF16)
    }

    /// Самый длинный чанк префилла, который помещается в кольцевой KV
    /// sliding-слоёв (`w + RING_SLACK` ёмкости): `None` — кольца нет, промпт
    /// можно префиллить целиком.
    pub fn max_prefill_chunk(&self) -> Option<usize> {
        let ring = self.ring_kv_ok()
            && (0..self.blocks.len()).any(|l| self.config.window_for(l).is_some());
        ring.then_some(RING_SLACK)
    }

    /// Достаётся ли хоть одному слою квантованный KV. Политика модели может
    /// просить MXFP8, но послойно он включается не везде
    /// ([`Self::layer_kv_mxfp8`]): у Gemma-4, например, ни один слой его не
    /// получает — sliding отсекает окно, global отсекает голова 512.
    pub fn kv_all_dense(&self) -> bool {
        (0..self.blocks.len()).all(|l| !self.layer_kv_mxfp8(l) && !self.layer_kv_nvfp4(l))
    }

    /// MXFP8 у ТАБЛИЦЫ эмбеддингов (gather ходит своим ядром). Отдельно от
    /// головы: голову граф переживает, её скретчи прогреваются до захвата.
    pub fn has_mxfp8_embed(&self) -> bool {
        self.embed_q
            .as_ref()
            .map(|q| q.dtype() == DType::MXFP8)
            .unwrap_or(false)
    }

    pub fn has_mxfp8_head_or_embed(&self) -> bool {
        self.embed_q
            .as_ref()
            .map(|q| q.dtype() == DType::MXFP8)
            .unwrap_or(false)
            || self.lm_head.quant_dtype() == Some(DType::MXFP8)
    }

    /// Зонд раскладки экспертов (карта / зеркало RAM / бандл) для виджетов
    /// службы — читается из другого потока без замка пайплайна.
    pub fn placement_probe(&self) -> Option<crate::placement::PlacementProbe> {
        self.placement.clone()
    }

    /// Кэш экспертов MoE в оффлоаде (см. `expert_cache`).
    pub fn expert_cache(&self) -> Option<&std::sync::Arc<crate::moe::ExpertCache>> {
        self.expert_cache.as_ref()
    }

    /// Подогнать кэш экспертов под фазу: оставить свободными `reserve` байт
    /// под активации (префилл чанком `tokens` токенов или шаг декода),
    /// остальное отдать экспертам. Без оффлоада экспертов — ничего.
    pub fn fit_expert_cache(&self, tokens: usize) {
        if let Some(cache) = &self.expert_cache {
            let hidden = self.config.hidden_size.max(1);
            // Активации чанка: остаток, нормы, внимание, плотный MLP и
            // выбранные эксперты — с запасом ~64 байта на элемент скрытого
            // слоя, плюс гигабайт на кэши ядер и слабину пулов.
            let reserve = (1usize << 30) + tokens * hidden * 64;
            cache.fit_to_vram(reserve);
        }
    }

    /// Таблица эмбеддингов в RAM (см. `embed_host`): device-пути (графы) с
    /// такой моделью не работают — выбор строк идёт через хост.
    pub fn embed_on_host(&self) -> bool {
        self.embed_host.is_some()
    }

    /// Строки таблицы в RAM → на карту: индексы (их мало) читаются на хост,
    /// выбранные строки едут одной копией.
    fn gather_host(&self, table: &Tensor, ids: &Tensor) -> Result<Tensor, ModelError> {
        let idx = ids.contiguous().and_then(|t| t.to_device(Device::Cpu)).coerr()?;
        table.index_select(0, &idx).and_then(|r| r.to_device(self.device)).coerr()
    }

    fn embed_tokens(&self, input_ids: &Tensor) -> Result<Tensor, ModelError> {
        if let Some(table) = &self.embed_host {
            let mut dims = input_ids.dims().to_vec();
            let flat = input_ids.contiguous().and_then(|t| t.reshape(vec![input_ids.numel()])).coerr()?;
            let emb = self.gather_host(table, &flat)?;
            dims.push(self.config.hidden_size);
            return emb.reshape(dims).coerr();
        }
        match (&self.embed_q, &self.embed) {
            (Some(q), _) => {
                let mut dims = input_ids.dims().to_vec();
                let flat = input_ids
                    .contiguous()
                    .and_then(|t| t.reshape(vec![input_ids.numel()]))
                    .coerr()?;
                let emb = q.embed_gather(&flat).coerr()?;
                let emb = if emb.dtype() != self.dtype { emb.to_dtype(self.dtype).coerr()? } else { emb };
                let emb = if emb.device() != self.device { emb.to_device(self.device).coerr()? } else { emb };
                let emb = if let Some((bs, signs)) = &self.embed_hadamard {
                    emb.hadamard_block(signs.as_ref(), *bs, true).coerr()?
                } else {
                    emb
                };
                dims.push(self.config.hidden_size);
                emb.reshape(dims).coerr()
            }
            (None, Some(t)) => token_embedding(input_ids, t).coerr(),
            (None, None) => Err(ModelError::Build("embed отсутствует".into())),
        }
    }

    /// Сырой gather эмбеддингов без `embed_scale`/`embed_rms_norm` — DFlash-драфтер
    /// эмбеддит anchor/mask-токены именно так (норма target'а к ним не применяется).
    pub fn embed_rows(&self, ids_flat: &Tensor) -> Result<Tensor, ModelError> {
        if let Some(table) = &self.embed_host {
            return self.gather_host(table, ids_flat);
        }
        match (&self.embed_q, &self.embed) {
            (Some(q), _) => {
                let emb = q.embed_gather(ids_flat).coerr()?;
                let emb = if emb.dtype() != self.dtype { emb.to_dtype(self.dtype).coerr()? } else { emb };
                let emb = if emb.device() != self.device { emb.to_device(self.device).coerr()? } else { emb };
                if let Some((bs, signs)) = &self.embed_hadamard {
                    emb.hadamard_block(signs.as_ref(), *bs, true).coerr()
                } else {
                    Ok(emb)
                }
            }
            (None, Some(t)) => t.embed_gather(ids_flat).coerr(),
            (None, None) => Err(ModelError::Build("embed отсутствует".into())),
        }
    }

    pub fn make_kv_cache(&self, batch: usize, max_seq: usize) -> Result<KvCache, ModelError> {
        self.make_kv_cache_ext(batch, max_seq, true)
    }

    /// Как [`Self::make_kv_cache`], но `allow_mxfp8=false` форсит плотный KV на
    /// всех слоях. Нужен вызывающим, которые читают кэш не flash-ядром —
    /// например энкодерный проход с key-padding маской
    /// ([`Self::forward_hidden_states`]): MXFP8-кэш там прочитать нечем.
    pub fn make_kv_cache_ext(
        &self,
        batch: usize,
        max_seq: usize,
        allow_mxfp8: bool,
    ) -> Result<KvCache, ModelError> {
        self.make_kv_cache_full(batch, max_seq, allow_mxfp8, true)
    }

    /// Как [`Self::make_kv_cache_ext`], но `allow_ring=false` заставляет
    /// sliding-слои держать кэш на всю длину. Нужен энкодерному проходу: он
    /// считает последовательность ОДНИМ куском, а кольцевой буфер рассчитан на
    /// чанки не длиннее окна.
    pub fn make_kv_cache_full(
        &self,
        batch: usize,
        max_seq: usize,
        allow_mxfp8: bool,
        allow_ring: bool,
    ) -> Result<KvCache, ModelError> {
        if max_seq == 0 {
            return Err(ModelError::Shape("make_kv_cache: max_seq must be > 0".into()));
        }
        if max_seq > self.rope_capacity {
            return Err(ModelError::Shape(format!(
                "make_kv_cache: max_seq {max_seq} > RoPE capacity {}",
                self.rope_capacity
            )));
        }
        let c = &self.config;
        let hd = c.head_dim;
        if self.kv_dtype == DType::MXFP8 && hd % 32 != 0 {
            // Квантованный кэш живёт блоками по 32 элемента. При head_dim не
            // кратном 32 `layer_kv_mxfp8` и так отдаёт всем слоям плотный
            // dtype (ставка «на токен» считается по нему же), так что ронять
            // загрузку незачем: MXFP8-KV — политика по умолчанию
            // (`optimal_profile`), и модель с hd=80 просто держит кэш плотным.
            eprintln!(
                "[llm] kv-dtype mxfp8 требует head_dim % 32 == 0 (hd={hd}) — \
                 KV-кэш остаётся в {:?}",
                self.dtype
            );
        }
        let ring_ok = allow_ring && self.ring_kv_ok();
        let mut layers = Vec::with_capacity(self.blocks.len());
        for l in 0..self.blocks.len() {
            let lc = match c.layer_kind(l) {
                LayerKind::Full => {
                    let cap = self.kv_layer_cap(l, max_seq, ring_ok);
                    let n_kv = c.kv_heads_at(l);
                    let hd = c.head_dim_at(l);
                    let nvfp4 = allow_mxfp8 && self.layer_kv_nvfp4(l);
                    let mxfp8 = !nvfp4 && allow_mxfp8 && self.layer_kv_mxfp8(l);
                    let (k, v, k_scale, v_scale) = if nvfp4 {
                        let nb = hd / 16;
                        (
                            Tensor::zeros(vec![batch, n_kv, cap, hd / 2], DType::U8, self.device).coerr()?,
                            Tensor::zeros(vec![batch, n_kv, cap, hd / 2], DType::U8, self.device).coerr()?,
                            Some(Tensor::zeros(vec![batch, n_kv, cap, nb], DType::U8, self.device).coerr()?),
                            Some(Tensor::zeros(vec![batch, n_kv, cap, nb], DType::U8, self.device).coerr()?),
                        )
                    } else if mxfp8 {
                        let nb = hd / 32;
                        (
                            Tensor::zeros(vec![batch, n_kv, cap, hd], DType::MXFP8, self.device).coerr()?,
                            Tensor::zeros(vec![batch, n_kv, cap, hd], DType::MXFP8, self.device).coerr()?,
                            Some(Tensor::zeros(vec![batch, n_kv, cap, nb], DType::U8, self.device).coerr()?),
                            Some(Tensor::zeros(vec![batch, n_kv, cap, nb], DType::U8, self.device).coerr()?),
                        )
                    } else {
                        (
                            Tensor::zeros(vec![batch, n_kv, cap, hd], self.dtype, self.device).coerr()?,
                            Tensor::zeros(vec![batch, n_kv, cap, hd], self.dtype, self.device).coerr()?,
                            None,
                            None,
                        )
                    };
                    LayerCache::Full(KvCacheLayer { k, v, k_scale, v_scale, start: 0, window: 0 })
                }
                LayerKind::Linear => {
                    let lin = c.linear.as_ref().unwrap();
                    LayerCache::Linear(GatedDeltaNetState::new(
                        lin.conv_dim(), lin.conv_kernel, lin.num_value_heads, lin.key_head_dim, lin.value_head_dim,
                    ))
                }
                LayerKind::ShortConv => {
                    let k = c.ext.as_ref().map_or(3, |e| e.short_conv_kernel).max(2);
                    LayerCache::Conv(ConvState { state: Tensor::zeros(vec![batch, k - 1, c.hidden_size], self.dtype, self.device).coerr()? })
                }
            };
            layers.push(lc);
        }
        Ok(KvCache { layers, seq_len: 0, max_seq, decode_graph: DecodeGraphSlot::default() })
    }

    /// Ёмкость кэша полного слоя `l`: слою с чужим KV — заглушка, sliding-слою
    /// с кольцом — окно с запасом, остальным — вся длина.
    fn kv_layer_cap(&self, l: usize, max_seq: usize, ring_ok: bool) -> usize {
        let c = &self.config;
        match c.window_for(l) {
            _ if c.kv_source(l).is_some() => 1,
            Some(w) if ring_ok => max_seq.min(w + RING_SLACK),
            _ => max_seq,
        }
    }

    /// Расширить кэш из [`Self::make_kv_cache`] до `max_seq` позиций, сохранив
    /// записанное: слои дорастают нулями до ёмкости, которую дал бы им новый
    /// кэш на `max_seq`. Кольцо, уже провернувшееся (`start > 0`), и так
    /// упёрлось в окно — его не трогаем. Позиции, снимки GDN и `seq_len`
    /// остаются годными; захваченный граф ссылался на старые буферы.
    pub fn grow_kv_cache(&self, cache: &mut KvCache, max_seq: usize) -> Result<(), ModelError> {
        if max_seq <= cache.max_seq {
            return Ok(());
        }
        if max_seq > self.rope_capacity {
            return Err(ModelError::Shape(format!(
                "grow_kv_cache: max_seq {max_seq} > RoPE capacity {}",
                self.rope_capacity
            )));
        }
        let ring_ok = self.ring_kv_ok();
        cache.decode_graph.clear();
        for (l, lc) in cache.layers.iter_mut().enumerate() {
            let LayerCache::Full(f) = lc else { continue };
            let cap = self.kv_layer_cap(l, max_seq, ring_ok);
            if f.start > 0 || cap <= f.k.dims()[2] {
                continue;
            }
            for t in [Some(&mut f.k), Some(&mut f.v), f.k_scale.as_mut(), f.v_scale.as_mut()].into_iter().flatten() {
                grow_dim2(t, cap)?;
            }
        }
        cache.max_seq = max_seq;
        Ok(())
    }

    pub fn forward(&self, input_ids: &Tensor, kv_cache: &mut KvCache) -> Result<Tensor, ModelError> {
        let hidden = self.forward_trunk(input_ids, kv_cache)?;
        self.head_at(&hidden, hidden.dims()[1] - 1)
    }

    pub fn embed_ids(&self, input_ids: &Tensor) -> Result<Tensor, ModelError> {
        let mut hidden = self.embed_tokens(input_ids)?;
        if let Some(scale) = self.embed_scale {
            hidden = hidden.mul_scalar(scale).coerr()?;
        }
        if let Some(w) = &self.embed_norm {
            hidden = rms_norm(&hidden, w, self.config.rms_norm_eps).coerr()?;
        }
        if let Some(p) = &self.ple {
            let pli = self.ple_inputs(p, input_ids, &hidden)?;
            *self.ple_cur.lock().unwrap_or_else(|e| e.into_inner()) = Some(pli);
        }
        Ok(hidden)
    }

    /// PLE на ближайший проход по готовым эмбеддингам (медиа уже подставлены),
    /// как в HF Gemma4: доля «по токену» — по `ids` (на местах медиа там
    /// pad-id), проекция — по `emb` после подстановки. Без PLE — ничего.
    pub fn set_ple_inputs(&self, ids: &Tensor, emb: &Tensor) -> Result<(), ModelError> {
        let Some(p) = &self.ple else { return Ok(()) };
        let pli = self.ple_inputs(p, ids, emb)?;
        *self.ple_cur.lock().unwrap_or_else(|e| e.into_inner()) = Some(pli);
        Ok(())
    }

    fn ple_inputs(&self, p: &ModelPle, ids: &Tensor, emb: &Tensor) -> Result<Tensor, ModelError> {
        let dims = ids.dims().to_vec();
        let host: Vec<u32> = ids
            .to_device(Device::Cpu)
            .and_then(|t| t.to_dtype(DType::U32))
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<u32>())
            .coerr()?;
        let width = p.rows.width();
        let mut buf = vec![0f32; host.len() * width];
        p.rows.rows(&host, &mut buf)?;
        let mut shape = dims.clone();
        shape.extend([p.layers, p.dim]);
        let tok = Tensor::from_vec(buf, shape.clone(), self.device)
            .and_then(|t| t.mul_scalar((p.dim as f32).sqrt()))
            .and_then(|t| t.to_dtype(self.dtype))
            .coerr()?;
        let proj = p.model_proj.forward(emb)?;
        let proj = proj
            .mul_scalar(1.0 / (self.config.hidden_size as f32).sqrt())
            .and_then(|t| t.reshape(shape))
            .coerr()?;
        let proj = rms_norm(&proj, &p.proj_norm, self.config.rms_norm_eps).coerr()?;
        let proj = if proj.dtype() != tok.dtype() { proj.to_dtype(tok.dtype()).coerr()? } else { proj };
        proj.add(&tok).and_then(|t| t.mul_scalar(std::f32::consts::FRAC_1_SQRT_2)).coerr()
    }

    /// Deepstack на ближайшие проходы (префилл промпта с медиа): после блока
    /// `k` к скрытым состояниям на абсолютных позициях `positions` (в KV)
    /// прибавляется `rows[k]` (`[positions.len(), hidden]`). `None` — снять.
    pub fn set_deepstack(&self, d: Option<Deepstack>) {
        *self.deepstack.lock().unwrap_or_else(|e| e.into_inner()) = d;
    }

    /// Добавки deepstack для блоков на участке KV `[past, past+s)`: по
    /// тензору `[batch=1, s, hidden]` на блок, `None` — участок без медиа.
    fn deepstack_addends(&self, past: usize, s: usize) -> Result<Vec<Option<Tensor>>, ModelError> {
        let guard = self.deepstack.lock().unwrap_or_else(|e| e.into_inner());
        let Some(d) = guard.as_ref() else { return Ok(Vec::new()) };
        // Отрезки подряд идущих позиций внутри участка: (позиция в участке, строка, длина).
        let mut runs: Vec<(usize, usize, usize)> = Vec::new();
        for (row, &p) in d.positions.iter().enumerate() {
            if p < past || p >= past + s {
                continue;
            }
            let at = p - past;
            match runs.last_mut() {
                Some((a, r, n)) if *a + *n == at && *r + *n == row => *n += 1,
                _ => runs.push((at, row, 1)),
            }
        }
        if runs.is_empty() {
            return Ok(Vec::new());
        }
        let h = self.config.hidden_size;
        let mut out = Vec::with_capacity(d.rows.len());
        for rows in &d.rows {
            let rows = rows.to_dtype(self.dtype).coerr()?;
            let mut parts: Vec<Tensor> = Vec::new();
            let mut cur = 0usize;
            for &(at, row, n) in &runs {
                if at > cur {
                    parts.push(Tensor::zeros(vec![at - cur, h], self.dtype, self.device).coerr()?);
                }
                parts.push(rows.narrow(0, row, n).and_then(|t| t.contiguous()).coerr()?);
                cur = at + n;
            }
            if cur < s {
                parts.push(Tensor::zeros(vec![s - cur, h], self.dtype, self.device).coerr()?);
            }
            let refs: Vec<&Tensor> = parts.iter().collect();
            out.push(Some(Tensor::cat(&refs, 0).and_then(|t| t.reshape(vec![1, s, h])).coerr()?));
        }
        Ok(out)
    }

    fn take_ple(&self) -> Option<Tensor> {
        self.ple_cur.lock().unwrap_or_else(|e| e.into_inner()).take()
    }

    fn apply_ple(&self, blk: &Block, idx: usize, out: Tensor, pli: Option<&Tensor>) -> Result<Tensor, ModelError> {
        let (Some(bp), Some(t), Some(p)) = (&blk.ple, pli, &self.ple) else { return Ok(out) };
        let d = out.dims().to_vec();
        let x = t
            .narrow(t.rank() - 2, idx, 1)
            .and_then(|x| x.contiguous())
            .and_then(|x| x.reshape(vec![d[0], d[1], p.dim]))
            .coerr()?;
        let g = bp.gate.forward(&out)?;
        let g = g.gelu_tanh().coerr()?;
        let x = if x.dtype() != g.dtype() { x.to_dtype(g.dtype()).coerr()? } else { x };
        let g = g.mul(&x).coerr()?;
        let y = bp.proj.forward(&g)?;
        let y = rms_norm(&y, &bp.post_norm, blk.rms_eps).coerr()?;
        let y = if y.dtype() != out.dtype() { y.to_dtype(out.dtype()).coerr()? } else { y };
        out.add(&y).coerr()
    }

    /// Логиты всех позиций `hidden [B, S, H]` → `[B, S, V]` (оценка качества кванта).
    pub fn head_all(&self, hidden: &Tensor) -> Result<Tensor, ModelError> {
        let normed = rms_norm(hidden, &self.final_norm, self.config.rms_norm_eps).coerr()?;
        self.lm_head_forward(&normed)
    }

    /// Финальная норма всех позиций `hidden [B, S, H]` (вход головы; у
    /// Drama 3 — ещё и вход башни кодбуков).
    pub fn normed_all(&self, hidden: &Tensor) -> Result<Tensor, ModelError> {
        rms_norm(hidden, &self.final_norm, self.config.rms_norm_eps).coerr()
    }

    pub fn normed_at(&self, hidden: &Tensor, idx: usize) -> Result<Tensor, ModelError> {
        let dev = self.device;
        let normed = prof(dev, "norm", || {
            rms_norm(hidden, &self.final_norm, self.config.rms_norm_eps).coerr()
        })?;
        normed.narrow(1, idx, 1).coerr()?.squeeze(1).coerr()
    }

    pub fn lm_head_forward(&self, x: &Tensor) -> Result<Tensor, ModelError> {
        let mut logits = prof(self.device, "lm_head", || self.lm_head.forward(x))?;
        if let Some(scale) = self.config.logit_scale {
            logits = logits.mul_scalar(scale).coerr()?;
        }
        if let Some(cap) = self.config.logit_softcap {
            logits = logits
                .mul_scalar(1.0 / cap)
                .and_then(|t| t.tanh())
                .and_then(|t| t.mul_scalar(cap))
                .coerr()?;
        }
        Ok(logits)
    }

    /// Сырые логиты головы — без масштаба и softcap (селектор DFlash-2
    /// считает решётку по ним).
    pub fn lm_head_raw(&self, x: &Tensor) -> Result<Tensor, ModelError> {
        prof(self.device, "lm_head", || self.lm_head.forward(x))
    }

    pub fn head_at(&self, hidden: &Tensor, idx: usize) -> Result<Tensor, ModelError> {
        let row = self.normed_at(hidden, idx)?;
        self.lm_head_forward(&row)
    }

    pub fn heads_all(&self, hidden: &Tensor) -> Result<Tensor, ModelError> {
        let normed = prof(self.device, "norm", || {
            rms_norm(hidden, &self.final_norm, self.config.rms_norm_eps).coerr()
        })?;
        let dims = normed.dims().to_vec();
        let flat = normed
            .reshape(vec![dims[0] * dims[1], dims[2]])
            .coerr()?;
        self.lm_head_forward(&flat)
    }

    pub fn forward_trunk(&self, input_ids: &Tensor, kv_cache: &mut KvCache) -> Result<Tensor, ModelError> {
        if input_ids.rank() != 2 {
            return Err(ModelError::Shape(format!("input_ids must be [B, S], got {:?}", input_ids.dims())));
        }
        let batch = input_ids.dims()[0];
        let s = input_ids.dims()[1];
        let past = kv_cache.seq_len;
        let hidden = self.embed_ids(input_ids)?;
        if dump_layers_on() { record_layer_norm(999, "embed", &hidden, s, past); }
        self.run_blocks(hidden, kv_cache, batch, s, RopePositions::Sequential)
    }

    pub fn forward_from_hidden(&self, hidden: &Tensor, kv_cache: &mut KvCache) -> Result<Tensor, ModelError> {
        self.forward_from_hidden_pos(hidden, kv_cache, RopePositions::Sequential)
    }

    /// Как [`Self::forward_from_hidden`], но с явными позициями RoPE
    /// (M-RoPE-таблицы мультимодального промпта).
    pub fn forward_from_hidden_pos(
        &self,
        hidden: &Tensor,
        kv_cache: &mut KvCache,
        rope_pos: RopePositions,
    ) -> Result<Tensor, ModelError> {
        self.forward_from_hidden_spans(hidden, kv_cache, rope_pos, &[])
    }

    /// Как [`Self::forward_from_hidden_pos`], но внутри перечисленных участков
    /// внимание ДВУСТОРОННЕЕ: токен видит весь свой участок, а не только
    /// предшествующую часть. Так устроены блоки картинки у Gemma-4
    /// (`use_bidirectional_attention = "vision"`). Участки задаются
    /// абсолютными позициями `[начало, конец)` в контексте.
    pub fn forward_from_hidden_spans(
        &self,
        hidden: &Tensor,
        kv_cache: &mut KvCache,
        rope_pos: RopePositions,
        spans: &[(usize, usize)],
    ) -> Result<Tensor, ModelError> {
        if hidden.rank() != 3 {
            return Err(ModelError::Shape(format!("hidden must be [B, S, H], got {:?}", hidden.dims())));
        }
        let batch = hidden.dims()[0];
        let s = hidden.dims()[1];
        let mut sink = Vec::new();
        self.run_blocks_tapped(hidden.clone(), kv_cache, batch, s, &[], &mut sink, rope_pos, spans)
    }

    /// Как [`Self::forward`], но с явными позициями RoPE — декод после
    /// M-RoPE-промпта идёт по 1D-позициям со сдвигом
    /// ([`RopePositions::Shifted`]).
    pub fn forward_pos(
        &self,
        input_ids: &Tensor,
        kv_cache: &mut KvCache,
        rope_pos: RopePositions,
    ) -> Result<Tensor, ModelError> {
        if input_ids.rank() != 2 {
            return Err(ModelError::Shape(format!("input_ids must be [B, S], got {:?}", input_ids.dims())));
        }
        let batch = input_ids.dims()[0];
        let s = input_ids.dims()[1];
        let hidden = self.embed_ids(input_ids)?;
        let hidden = self.run_blocks(hidden, kv_cache, batch, s, rope_pos)?;
        self.head_at(&hidden, hidden.dims()[1] - 1)
    }

    /// Как [`Self::forward_trunk`], но дополнительно возвращает выходы блоков
    /// `taps` (в порядке `taps`) — hidden-фичи для внешних потребителей
    /// (DFlash-драфтер берёт слои target'а). Индексация как у HF
    /// `hidden_states[i+1]` = выход блока `i`.
    pub fn forward_trunk_tapped(
        &self,
        input_ids: &Tensor,
        kv_cache: &mut KvCache,
        taps: &[usize],
    ) -> Result<(Tensor, Vec<Tensor>), ModelError> {
        if input_ids.rank() != 2 {
            return Err(ModelError::Shape(format!("input_ids must be [B, S], got {:?}", input_ids.dims())));
        }
        let batch = input_ids.dims()[0];
        let s = input_ids.dims()[1];
        let hidden = self.embed_ids(input_ids)?;
        let mut tapped = Vec::with_capacity(taps.len());
        let out = self.run_blocks_tapped(hidden, kv_cache, batch, s, taps, &mut tapped, RopePositions::Sequential, &[])?;
        Ok((out, tapped))
    }

    fn run_blocks(
        &self,
        hidden: Tensor,
        kv_cache: &mut KvCache,
        batch: usize,
        s: usize,
        rope_pos: RopePositions,
    ) -> Result<Tensor, ModelError> {
        let mut sink = Vec::new();
        self.run_blocks_tapped(hidden, kv_cache, batch, s, &[], &mut sink, rope_pos, &[])
    }

    #[allow(clippy::too_many_arguments)]
    fn run_blocks_tapped(
        &self,
        mut hidden: Tensor,
        kv_cache: &mut KvCache,
        batch: usize,
        s: usize,
        taps: &[usize],
        tapped: &mut Vec<Tensor>,
        rope_pos: RopePositions,
        spans: &[(usize, usize)],
    ) -> Result<Tensor, ModelError> {
        let past = kv_cache.seq_len;
        if past + s > kv_cache.max_seq {
            return Err(ModelError::Shape(format!("KV overflow: past {past} + s {s} > max_seq {}", kv_cache.max_seq)));
        }
        let dev = self.device;
        let dump_layers = dump_layers_on();
        let pli = self.take_ple();
        let deepstack = if batch == 1 { self.deepstack_addends(past, s)? } else { Vec::new() };

        // Один блок (attn/linear-mixer + MLP) → новый hidden. Вынесено в замыкание,
        // чтобы общий код работал и в резидентном цикле, и в host-stream (блок
        // приходит уже на GPU). KV персистентный (kv_cache.layers[idx]).
        let step = |idx: usize, blk: &Block, hidden: &Tensor, kv_cache: &mut KvCache|
            -> Result<Tensor, ModelError> {
            let residual = hidden.clone();
            let h = prof(dev, "norm", || rms_norm(hidden, &blk.pre_attn_norm, blk.rms_eps).coerr())?;
            let is_lin = matches!(&blk.mixer, Mixer::Linear(_));
            let cache_idx = self.config.kv_source(idx).unwrap_or(idx);
            let mixed = match &blk.mixer {
                Mixer::Full(fa) => prof(dev, "attn_full", || fa.forward(&h, &mut kv_cache.layers[cache_idx], past, s, batch, self.rope_at(idx), self.kv_dtype, self.device, self.dtype, None, rope_pos, spans))?,
                Mixer::Linear(la) => prof(dev, "attn_linear", || la.forward(&h, &mut kv_cache.layers[idx], s, self.device, self.dtype))?,
                Mixer::Conv(sc) => prof(dev, "short_conv", || sc.forward(&h, &mut kv_cache.layers[idx]))?,
            };
            let mixed = apply_opt_norm(&mixed, blk.post_attn_norm.as_ref(), blk.post_eps)?;
            let hidden = prof(dev, "residual", || residual.add(&mixed).coerr())?;
            if dump_layers { record_layer_norm(idx, if is_lin { "lin_attn" } else { "full_attn" }, &hidden, s, past); }

            let residual2 = hidden.clone();
            let h = prof(dev, "norm", || rms_norm(&hidden, &blk.pre_mlp_norm, blk.rms_eps).coerr())?;
            let mlp_out = prof(dev, "mlp", || blk.mlp.forward(&h))?;
            let mlp_out = self.ffn_branches(blk, &hidden, mlp_out, batch, s)?;
            let mlp_out = apply_opt_norm(&mlp_out, blk.post_mlp_norm.as_ref(), blk.post_eps)?;
            let out = prof(dev, "residual", || residual2.add(&mlp_out).coerr())?;
            let out = self.apply_ple(blk, idx, out, pli.as_ref())?;
            let out = match blk.layer_scalar {
                Some(a) if a != 1.0 => out.mul_scalar(a).coerr()?,
                _ => out,
            };
            if dump_layers { record_layer_norm(idx, "mlp", &out, s, past); }
            Ok(out)
        };

        // Резидентные блоки идут как есть, нерезидентные приезжают с хоста —
        // решает `for_each_block`, здесь разница только в послойной синхре
        // (на стриме её делает сам префетч).
        let sync_ord = match (self.device, !self.streams_blocks(s)) {
            (Device::Cuda(o), true) => Some(o),
            _ => None,
        };
        self.for_each_block(dev, s, |idx, blk| {
            hidden = step(idx, blk, &hidden, kv_cache)?;
            if let Some(Some(a)) = deepstack.get(idx) {
                hidden = hidden.add(a).coerr()?;
            }
            if crate::ablit::is_active() {
                hidden = crate::ablit::apply_active(idx, hidden.clone())?;
            }
            if taps.contains(&idx) {
                tapped.push(hidden.clone());
            }
            if let Some(o) = sync_ord {
                synaptix_core::device::cuda::layer_sync(o, s >= 64);
            }
            Ok(())
        })?;
        kv_cache.seq_len = past + s;
        Ok(hidden)
    }

    /// Выход FFN-части блока: у обычной модели это выход плотного MLP, у
    /// модели с MoE-веткой — сумма `post_1(mlp)` и `post_2(moe)`, где роутер и
    /// эксперты смотрят на вход блока ДО pre-нормы MLP (Gemma-4).
    fn ffn_branches(
        &self,
        blk: &Block,
        block_in: &Tensor,
        mlp_out: Tensor,
        batch: usize,
        s: usize,
    ) -> Result<Tensor, ModelError> {
        let Some(moe) = &blk.moe else { return Ok(mlp_out) };
        let dev = self.device;
        let h = self.config.hidden_size;
        let flat = |t: &Tensor| t.reshape(vec![batch * s, h]).and_then(|x| x.contiguous()).coerr();
        let router_in = prof(dev, "moe_norm", || {
            rms_norm(block_in, &moe.router_norm, blk.rms_eps).coerr()
        })?;
        let expert_in = prof(dev, "moe_norm", || {
            rms_norm(block_in, &moe.pre_norm, blk.rms_eps).coerr()
        })?;
        let moe_out = prof(dev, "moe", || {
            moe.ffn.forward_routed(&flat(&expert_in)?, Some(&flat(&router_in)?))
        })?;
        let moe_out = moe_out.reshape(vec![batch, s, h]).coerr()?;
        let dense = rms_norm(&mlp_out, &moe.post_dense, blk.post_eps).coerr()?;
        let sparse = rms_norm(&moe_out, &moe.post_moe, blk.post_eps).coerr()?;
        let sparse = if sparse.dtype() == dense.dtype() {
            sparse
        } else {
            sparse.to_dtype(dense.dtype()).coerr()?
        };
        prof(dev, "residual", || dense.add(&sparse).coerr())
    }

    /// Энкодер-проход: вернуть ВСЕ hidden states как HF `output_hidden_states=True`:
    /// `[emb после ×embed_scale, выход слоёв 0..N-2, final_norm(выход слоя N-1)]` —
    /// итого `num_hidden_layers + 1` тензоров формы `[B, S, hidden]`. Без narrow
    /// последнего токена и без lm_head (нужно для текст-кондишена LTX-2.3).
    /// `attention_mask` (`[B,S]`, 1=valid / 0=pad) → аддитивная key-padding маска
    /// (LTX Gemma токенизирует left-pad); позиции RoPE — абсолютные `[0..S)` (HF при
    /// паддинге не сдвигает position_ids). Только full-attention модели (как Gemma).
    pub fn forward_hidden_states(
        &self,
        input_ids: &Tensor,
        attention_mask: Option<&Tensor>,
    ) -> Result<Vec<Tensor>, ModelError> {
        if input_ids.rank() != 2 {
            return Err(ModelError::Shape(format!("input_ids must be [B, S], got {:?}", input_ids.dims())));
        }
        let batch = input_ids.dims()[0];
        let s = input_ids.dims()[1];
        let dev = self.device;
        // Энкодерный проход читает KV через sdpa/flash-window, не через
        // mxfp8kv-ядро → кэш всегда плотный, даже если политика модели MXFP8.
        let mut kv = self.make_kv_cache_full(batch, s, false, false)?;

        // key-padding bias [1,S]: 0 для valid, MASK_NEG для pad → broadcast_add к
        // causal-маске [s,s] внутри FullAttn (scaled_dot_attention бродкастит [s,s]
        // по batch/heads). (mask-1)*|MASK_NEG|: 1→0, 0→MASK_NEG. Энкодер LTX подаёт
        // один промпт за раз (batch=1) — общая [s,s]-маска корректна.
        if attention_mask.is_some() && batch != 1 {
            return Err(ModelError::Shape("forward_hidden_states: key-padding поддержан только для batch=1".into()));
        }
        let pad_bias = match attention_mask {
            Some(m) => {
                let m = m.reshape(vec![1, s]).coerr()?.to_dtype(DType::F32).coerr()?;
                let b = m.add_scalar(-1.0).coerr()?.mul_scalar(-MASK_NEG).coerr()?;
                Some(b.to_dtype(self.dtype).coerr()?)
            }
            None => None,
        };
        let pad_ref = pad_bias.as_ref();

        let mut hidden = self.embed_ids(input_ids)?;
        let _ = self.take_ple();
        let mut states: Vec<Tensor> = Vec::with_capacity(self.blocks.len() + 1);
        let mut step = |idx: usize, blk: &Block, hidden: &Tensor, kv: &mut KvCache|
            -> Result<Tensor, ModelError> {
            states.push(hidden.clone()); // HF hidden_states[idx] = вход блока idx
            let residual = hidden.clone();
            let h = rms_norm(hidden, &blk.pre_attn_norm, blk.rms_eps).coerr()?;
            let mixed = match &blk.mixer {
                Mixer::Full(fa) => fa.forward(
                    &h, &mut kv.layers[idx], 0, s, batch, self.rope_at(idx),
                    self.kv_dtype, dev, self.dtype, pad_ref, RopePositions::Sequential, &[],
                )?,
                Mixer::Conv(sc) => sc.forward(&h, &mut kv.layers[idx])?,
                Mixer::Linear(_) => {
                    return Err(ModelError::Forward(
                        "forward_hidden_states: linear-слои не поддержаны (только full-attention)".into(),
                    ))
                }
            };
            let mixed = apply_opt_norm(&mixed, blk.post_attn_norm.as_ref(), blk.post_eps)?;
            let hidden = residual.add(&mixed).coerr()?;

            let residual2 = hidden.clone();
            let h = rms_norm(&hidden, &blk.pre_mlp_norm, blk.rms_eps).coerr()?;
            let mlp_out = blk.mlp.forward(&h)?;
            if blk.moe.is_some() {
                return Err(ModelError::Forward(
                    "forward_hidden_states: MoE-ветка не поддержана".into(),
                ));
            }
            let mlp_out = apply_opt_norm(&mlp_out, blk.post_mlp_norm.as_ref(), blk.post_eps)?;
            let out = residual2.add(&mlp_out).coerr()?;
            // Gemma 4: множитель слоя — как в обычном forward (иначе скрытые
            // состояния для текстовых кодеров видео-моделей расходятся).
            match blk.layer_scalar {
                Some(a) if a != 1.0 => out.mul_scalar(a).coerr(),
                _ => Ok(out),
            }
        };
        self.for_each_block(dev, s, |idx, blk| {
            hidden = step(idx, blk, &hidden, &mut kv)?;
            Ok(())
        })?;
        // HF: последнее состояние = final_norm(выход последнего слоя).
        states.push(rms_norm(&hidden, &self.final_norm, self.config.rms_norm_eps).coerr()?);
        Ok(states)
    }

    pub fn make_decode_state(&self) -> Result<DecodeState, ModelError> {
        self.make_decode_state_batched(1)
    }

    /// Batched decode state for `batch` independent rows (per-row token +
    /// position). `batch==1` is the ordinary single-sequence decode.
    pub fn make_decode_state_batched(&self, batch: usize) -> Result<DecodeState, ModelError> {
        let npu = self.npu_decode_ready();
        if !npu && !self.config.graph_decode_ok() {
            return Err(ModelError::Forward("make_decode_state: профиль не поддержан CUDA-graph (два реальных RoPE)".into()));
        }
        if !npu && self.config.sliding_window.is_some() && !self.ring_kv_ok() {
            return Err(ModelError::Forward(
                "make_decode_state: sliding-профиль требует ring-KV (CUDA, f16/bf16, hd=128)".into(),
            ));
        }
        let dev = self.device;
        let input = Tensor::from_vec(vec![0u32; batch], vec![batch, 1], dev).coerr()?;
        let pos_dev = Tensor::from_vec(vec![0u32; batch], vec![batch], dev).coerr()?;
        let rope_pos_dev = Tensor::from_vec(vec![0u32; batch], vec![batch], dev).coerr()?;
        let tcache_dev = Tensor::from_vec(vec![0u32; batch], vec![batch], dev).coerr()?;
        let ring_pos_dev = Tensor::from_vec(vec![0u32; batch], vec![batch], dev).coerr()?;
        let ring_len_dev = Tensor::from_vec(vec![0u32; batch], vec![batch], dev).coerr()?;
        let dup = |r: &RopeCache| -> Result<(Tensor, Tensor), ModelError> {
            let (cos, sin) = (r.cos(), r.sin());
            Ok((
                Tensor::cat(&[cos, cos], 1).coerr()?.to_dtype(self.dtype).coerr()?,
                Tensor::cat(&[sin, sin], 1).coerr()?.to_dtype(self.dtype).coerr()?,
            ))
        };
        let rope = if self.config.rope_global.rotary_dim > 0 {
            &self.rope_global
        } else {
            self.rope_local.as_ref().unwrap_or(&self.rope_global)
        };
        let (rope_cos, rope_sin) = dup(rope)?;
        let (rope_cos_local, rope_sin_local) = match self.rope_local.as_ref() {
            Some(r) if self.config.rope_global.rotary_dim > 0 => {
                let (c, s) = dup(r)?;
                (Some(c), Some(s))
            }
            _ => (None, None),
        };
        let logits = Tensor::zeros(vec![batch, self.config.vocab_size], self.dtype, dev).coerr()?;
        Ok(DecodeState {
            input,
            pos_dev,
            rope_pos_dev,
            tcache_dev,
            ring_pos_dev,
            ring_len_dev,
            rope_cos,
            rope_sin,
            rope_cos_local,
            rope_sin_local,
            logits,
        })
    }

    pub fn ring_prepare_decode(&self, kv: &mut KvCache, pos: usize) -> Result<usize, ModelError> {
        let Some(w) = self.config.sliding_window else { return Ok(0) };
        if !self.ring_kv_ok() {
            return Ok(0);
        }
        let mut start = 0usize;
        for l in 0..self.blocks.len() {
            if self.config.window_for(l).is_none() {
                continue;
            }
            let LayerCache::Full(kvl) = &mut kv.layers[l] else { continue };
            let cap = kvl.k.dims()[2];
            if pos - kvl.start + 1 > cap {
                let lo_global = (pos + 1).saturating_sub(w);
                let keep = pos - lo_global;
                if keep > 0 {
                    let src = lo_global - kvl.start;
                    let tk = kvl.k.narrow(2, src, keep).coerr()?.contiguous().coerr()?;
                    let tv = kvl.v.narrow(2, src, keep).coerr()?.contiguous().coerr()?;
                    kvl.k.kv_append_inplace(&tk, 0).coerr()?;
                    kvl.v.kv_append_inplace(&tv, 0).coerr()?;
                }
                kvl.start = lo_global;
                kvl.window = w;
            }
            start = kvl.start;
        }
        Ok(start)
    }

    /// Засеять/восстановить device-зеркала linear-слоёв из host-состояния KV.
    /// Вызывается (а) после prefill — создать dev-state из накопленного host-scan;
    /// (б) после graph-capture — восстановить S0 (capture/warmup продвинули
    /// dev-state, т.к. рекуррентность НЕ идемпотентна, а host-векторы не тронуты).
    /// No-op для моделей без linear-слоёв.
    pub fn sync_decode_dev_state(&self, kv: &mut KvCache) -> Result<(), ModelError> {
        let lin = match self.config.linear.as_ref() {
            Some(l) => l,
            None => return Ok(()),
        };
        let dev_dt = if self.dtype == DType::BF16 { DType::BF16 } else { DType::F16 };
        for lc in kv.layers.iter_mut() {
            if let LayerCache::Linear(s) = lc {
                s.sync_to_device_dtype(
                    self.device,
                    lin.conv_dim(),
                    lin.conv_kernel,
                    lin.num_value_heads,
                    lin.key_head_dim,
                    lin.value_head_dim,
                    dev_dt,
                )
                .coerr()?;
            }
        }
        Ok(())
    }

    /// Обратный синк device→host linear-состояния (после graph-decode). Нужен для
    /// prefix-KV-кэша: следующий ход продолжает host-scan с верного состояния.
    /// No-op для моделей без linear-слоёв.
    pub fn sync_decode_host_state(&self, kv: &mut KvCache) -> Result<(), ModelError> {
        if self.config.linear.is_none() {
            return Ok(());
        }
        for lc in kv.layers.iter_mut() {
            if let LayerCache::Linear(s) = lc {
                s.sync_to_host().coerr()?;
            }
        }
        Ok(())
    }

    /// Есть ли в модели linear-слои (GatedDeltaNet). Для них рекуррентное состояние
    /// нельзя «отмотать» к произвольному префиксу — кэш переиспользуем только как
    /// полное расширение последовательности.
    pub fn has_linear_layers(&self) -> bool {
        self.config.linear.is_some()
    }

    /// Готова ли модель к графовому декоду: профиль конфига плюс веса —
    /// MoE-ветка обязана уметь считаться целиком на карте (иначе внутри шага
    /// будет выгрузка на хост, а под захватом графа она нелегальна).
    /// Годится ли модель для общего графового декода
    /// ([`crate::generate::generate_graph_streaming_resume`]): device-путь
    /// шага готов, счёт F16/BF16, нет linear-слоёв (их состояние гибрид
    /// синхронизирует сам — у него свой графовый цикл). Квантованный KV,
    /// MXFP8-голова и MXFP8-эмбеддинги графу не мешают: append/чтение KV и
    /// gather эмбеддинга берут позицию и токен из device-буферов.
    pub fn graph_decode_supported(&self) -> bool {
        let no = |why: String| {
            if trace_graph() {
                eprintln!("[GRAPH_NO] {why}");
            }
            false
        };
        if !matches!(self.dtype, DType::F16 | DType::BF16) {
            return no(format!("счёт {:?}", self.dtype));
        }
        if self.blocks.iter().any(|b| matches!(b.mixer, Mixer::Linear(_))) {
            return no("linear-слои (у гибрида свой графовый цикл)".into());
        }
        self.graph_decode_ready()
    }

    /// Прогреть кэш экспертов в RAM под декод (один раз за загрузку): ёмкость
    /// под шаг декода, затем эксперты вразбивку по слоям (i-й эксперт каждого
    /// слоя, потом i+1-й…) до 85 % ёмкости — так каждому слою достаётся
    /// доля, а активациям шага остаётся запас (кэш, забитый под ёмкость
    /// подряд по слоям, оставлял последние слои пустыми и шёл в вытеснения).
    /// Без оффлоада — ничего.
    pub fn warm_expert_cache(&self) -> usize {
        let Some(cache) = &self.expert_cache else { return 0 };
        if !cache.take_warm() {
            return 0;
        }
        self.fit_expert_cache(1);
        let started = std::time::Instant::now();
        let layers: Vec<&crate::moe::MoeFfn> = self
            .blocks
            .iter()
            .filter_map(|b| match &b.mlp {
                Ffn::Moe(m) => Some(m),
                Ffn::Dense(_) => b.moe.as_ref().map(|m| &m.ffn),
            })
            .filter(|m| m.expert_bytes() > 0)
            .collect();
        let budget = cache.capacity_bytes() / 100 * 85;
        let max_e = layers.iter().map(|m| m.num_experts()).max().unwrap_or(0);
        let mut n = 0usize;
        'outer: for id in 0..max_e {
            for m in &layers {
                if cache.used_bytes() + m.expert_bytes() > budget {
                    break 'outer;
                }
                match m.warm_one(id) {
                    Ok(true) => n += 1,
                    Ok(false) => {}
                    Err(_) => break 'outer,
                }
            }
        }
        if n > 0 {
            if let Some(c) = self.expert_cache_stats() {
                eprintln!(
                    "[synaptix] кэш экспертов прогрет: {} экспертов ({:.1} ГБ) за {:.1} с",
                    n,
                    c.bytes as f64 / (1u64 << 30) as f64,
                    started.elapsed().as_secs_f64()
                );
            }
        }
        n
    }

    /// Статистика кэша экспертов в RAM (`None` — эксперты резидентны).
    pub fn expert_cache_stats(&self) -> Option<crate::moe::ExpertCacheStats> {
        self.blocks.iter().find_map(|b| match &b.mlp {
            Ffn::Moe(m) => m.cache_stats(),
            Ffn::Dense(_) => b.moe.as_ref().and_then(|m| m.ffn.cache_stats()),
        })
    }

    /// Годен ли device-шаг декода ([`Self::forward_decode_dev`]) для захвата
    /// в CUDA-граф: [`Self::device_step_ready`] и ни одной выгрузки на хост.
    pub fn graph_decode_ready(&self) -> bool {
        self.device_step_ready_inner(true, false)
    }

    /// Годен ли device-шаг декода вообще: как [`Self::graph_decode_ready`],
    /// но MoE с экспертами в RAM допускается слитым путём (top-k читает
    /// хост — шаг без захвата графа).
    pub fn device_step_ready(&self) -> bool {
        self.device_step_ready_inner(false, false)
    }

    /// Как [`Self::device_step_ready`], но для шага по готовому эмбеддингу
    /// ([`Self::forward_decode_dev_hidden`]): таблица эмбеддингов в RAM не мешает.
    pub fn device_step_ready_hidden(&self) -> bool {
        self.device_step_ready_inner(false, true)
    }

    fn device_step_ready_inner(&self, capture: bool, external_embed: bool) -> bool {
        let trace = trace_graph();
        let no = |why: &str| {
            if trace {
                eprintln!("[GRAPH_NO] {why}");
            }
            false
        };
        if !self.config.graph_decode_ok() {
            return no("профиль конфига");
        }
        if self.lora_active() {
            return no("включён адаптер LoRA (слитые ядра читают веса мимо добавки)");
        }
        if self.config.sliding_window.is_some() && !self.ring_kv_ok() {
            return no("sliding без ring-KV");
        }
        if !matches!(self.device, Device::Cuda(_)) {
            return no("не CUDA");
        }
        if !self.blocks_all_resident() {
            return no("блоки не резидентны");
        }
        if self.embed_on_host() && !external_embed {
            return no("эмбеддинги в RAM");
        }
        for (i, b) in self.blocks.iter().enumerate() {
            if let Some(m) = &b.moe {
                if !m.ffn.dev_path_ready() {
                    return no(&format!("MoE слоя {i} без device-пути"));
                }
            }
            if let Ffn::Moe(m) = &b.mlp {
                // Без захвата слой с экспертами в RAM годится: слитый путь
                // читает top-k на хосте, прочие (MXFP8-эксперты крайних
                // слоёв) идут хост-маршрутизацией внутри device-шага.
                if !m.dev_path_ready() && (capture || !m.offloaded()) {
                    return no(&format!("эксперты слоя {i} без device-пути"));
                }
            }
        }
        true
    }

    pub fn npu_decode_ready(&self) -> bool {
        !self.lora_active()
            && matches!(self.device, Device::Npu(_))
            && self.blocks_all_resident()
            && self.blocks.iter().all(|b| matches!(b.mixer, Mixer::Full(_) | Mixer::Conv(_)) && b.moe.is_none())
    }

    pub fn forward_decode_dev(&self, state: &mut DecodeState, kv: &mut KvCache) -> Result<(), ModelError> {
        self.forward_decode_dev_inner(state, kv, None).map(|_| ())
    }

    /// Device-шаг декода по ГОТОВОМУ эмбеддингу входа `emb` `[1, H]` (вместо
    /// строки таблицы по `state.input`) — для моделей, у которых вход шага
    /// собирается снаружи (Drama 3: токен кадра + код кодбука). Возвращает
    /// состояние после финальной нормы `[1, H]`; голова не считается и
    /// `state.logits` не трогается. Позицию задаёт `state.update(_, pos)`.
    pub fn forward_decode_dev_hidden(&self, state: &mut DecodeState, kv: &mut KvCache, emb: &Tensor) -> Result<Tensor, ModelError> {
        self.forward_decode_dev_inner(state, kv, Some(emb))?.ok_or_else(|| ModelError::Forward("forward_decode_dev_hidden: нет состояния".into()))
    }

    fn forward_decode_dev_inner(&self, state: &mut DecodeState, kv: &mut KvCache, emb_in: Option<&Tensor>) -> Result<Option<Tensor>, ModelError> {
        let npu = self.npu_decode_ready();
        if !npu && !self.device_step_ready_inner(false, emb_in.is_some()) {
            return Err(ModelError::Forward(
                "forward_decode_dev: профиль не поддержан (MoE без device-пути, оффлоад блоков или sliding без ring-KV)".into(),
            ));
        }
        if !npu && self.config.sliding_window.is_some() && !self.ring_kv_ok() {
            return Err(ModelError::Forward("forward_decode_dev: sliding без ring-KV не поддержан".into()));
        }
        let dev = self.device;
        let b = state.input.dims()[0];
        let ids_flat = state.input.reshape(vec![b]).coerr()?;
        let emb = match emb_in {
            Some(e) => e.clone(),
            None => prof(dev, "embed_gather", || self.embed_rows(&ids_flat))?,
        };
        let mut hidden = emb.reshape(vec![b, 1, self.config.hidden_size]).coerr()?;
        if let Some(scale) = self.embed_scale {
            hidden = hidden.mul_scalar(scale).coerr()?;
        }
        if let Some(w) = &self.embed_norm {
            hidden = rms_norm(&hidden, w, self.config.rms_norm_eps).coerr()?;
        }
        let pli = match &self.ple {
            Some(p) => Some(self.ple_inputs(p, &state.input, &hidden)?),
            None => None,
        };
        let nb = self.blocks.len();
        let mut h = prof(dev, "rms_norm", || {
            rms_norm(&hidden, &self.blocks[0].pre_attn_norm, self.blocks[0].rms_eps)
        })
        .coerr()?;
        let mut h_pair: Option<(Tensor, Tensor)> = None;
        let ablit_on = crate::ablit::is_active();
        for idx in 0..nb {
            let blk = &self.blocks[idx];
            if b == 1 && !ablit_on && self.fused_hybrid_ok(blk) {
                let next_blk = if idx + 1 < nb { Some(&self.blocks[idx + 1]) } else { None };
                let (new_hidden, next_h, next_pair) = self.forward_block_fused_hybrid(
                    blk,
                    next_blk,
                    &h,
                    h_pair.take(),
                    &hidden,
                    &mut kv.layers[idx],
                    state,
                )?;
                hidden = new_hidden;
                if let Some(nh) = next_h {
                    h = nh;
                }
                h_pair = next_pair;
                continue;
            }
            let cache_ok = matches!(
                &kv.layers[idx],
                LayerCache::Full(l)
                    if (l.k.dtype() == DType::BF16 && l.v.dtype() == DType::BF16)
                        || (l.k.dtype() == DType::U8 && l.v.dtype() == DType::U8 && l.k_scale.is_some())
            );
            let dense = !self.fused_block_ok(blk) && self.fused_block_dense_ok(blk);
            if b == 1 && !ablit_on && cache_ok && (dense || self.fused_block_ok(blk)) {
                let next_blk = if idx + 1 < nb { Some(&self.blocks[idx + 1]) } else { None };
                let (new_hidden, next_h, next_pair) = self.forward_block_fused(
                    blk,
                    next_blk,
                    &h,
                    h_pair.take(),
                    &hidden,
                    &mut kv.layers[idx],
                    state,
                    dense,
                )?;
                hidden = new_hidden;
                if let Some(nh) = next_h {
                    h = nh;
                }
                h_pair = next_pair;
                continue;
            }
            h_pair = None;
            let cache_idx = self.config.kv_source(idx).unwrap_or(idx);
            let mixed = match &blk.mixer {
                Mixer::Full(fa) if b == 1 && matches!(self.dtype, DType::BF16 | DType::F16) && fa.fused_hybrid_ready(dev, self.block_kv_fmt(fa)) => {
                    let fmt = fa.hybrid_fused_fmt().ok_or_else(|| missing("hybrid_fused_fmt"))?;
                    let h_row = h.reshape(vec![1usize, self.config.hidden_size]).coerr()?;
                    let pair = prof(dev, "attn_quant", || match fmt {
                        DType::MXFP8 => h_row.mxfp8_quantize_act(),
                        _ => h_row.nvfp4_quantize_act(),
                    })
                    .coerr()?;
                    fa.forward_decode_fused(FusedIn::Pair(&pair), &mut kv.layers[cache_idx], state, self.dtype)?
                        .reshape(vec![1usize, 1, self.config.hidden_size])
                        .coerr()?
                }
                Mixer::Full(fa) => fa.forward_decode_dev(&h, &mut kv.layers[cache_idx], state)?,
                Mixer::Linear(la) => la.forward_decode_dev(&h, &mut kv.layers[idx])?,
                Mixer::Conv(sc) => sc.forward(&h, &mut kv.layers[idx])?,
            };
            let mixed = apply_opt_norm(&mixed, blk.post_attn_norm.as_ref(), blk.post_eps)?;
            let (new_hidden, h_mlp) =
                fused_add_norm(dev, &mixed, &hidden, &blk.pre_mlp_norm, blk.rms_eps)?;
            hidden = new_hidden;
            let mlp_out = blk.mlp.forward_decode(&h_mlp)?;
            let mlp_out = match &blk.moe {
                None => mlp_out,
                Some(moe) => {
                    let hsz = self.config.hidden_size;
                    let flat = |t: &Tensor| t.reshape(vec![b, hsz]).and_then(|x| x.contiguous()).coerr();
                    let router_in = rms_norm(&hidden, &moe.router_norm, blk.rms_eps).coerr()?;
                    let expert_in = rms_norm(&hidden, &moe.pre_norm, blk.rms_eps).coerr()?;
                    let moe_out = prof(dev, "moe_dev", || {
                        moe.ffn.forward_dev(&flat(&expert_in)?, Some(&flat(&router_in)?))
                    })?;
                    let moe_out = moe_out.reshape(vec![b, 1, hsz]).coerr()?;
                    let dense = rms_norm(&mlp_out, &moe.post_dense, blk.post_eps).coerr()?;
                    let sparse = rms_norm(&moe_out, &moe.post_moe, blk.post_eps).coerr()?;
                    let sparse = if sparse.dtype() == dense.dtype() {
                        sparse
                    } else {
                        sparse.to_dtype(dense.dtype()).coerr()?
                    };
                    dense.add(&sparse).coerr()?
                }
            };
            let mlp_out = apply_opt_norm(&mlp_out, blk.post_mlp_norm.as_ref(), blk.post_eps)?;
            if blk.ple.is_some() || blk.layer_scalar.is_some_and(|a| a != 1.0) || crate::ablit::is_active() {
                hidden = hidden.add(&mlp_out).coerr()?;
                hidden = self.apply_ple(blk, idx, hidden, pli.as_ref())?;
                if let Some(a) = blk.layer_scalar.filter(|a| *a != 1.0) {
                    hidden = hidden.mul_scalar(a).coerr()?;
                }
                if crate::ablit::is_active() {
                hidden = crate::ablit::apply_active(idx, hidden.clone())?;
            }
                if idx + 1 < nb {
                    let nx = &self.blocks[idx + 1];
                    h = rms_norm(&hidden, &nx.pre_attn_norm, nx.rms_eps).coerr()?;
                }
                continue;
            }
            if idx + 1 < nb {
                let nb_next = &self.blocks[idx + 1];
                let (new_hidden2, h_next) =
                    fused_add_norm(dev, &mlp_out, &hidden, &nb_next.pre_attn_norm, nb_next.rms_eps)?;
                hidden = new_hidden2;
                h = h_next;
            } else {
                hidden = prof(dev, "residual_add", || hidden.add(&mlp_out)).coerr()?;
            }
        }

        let last_in = hidden.reshape(vec![b, self.config.hidden_size]).coerr()?;
        if emb_in.is_some() {
            return Ok(Some(rms_norm(&last_in, &self.final_norm, self.config.rms_norm_eps).coerr()?));
        }
        let logits = if b == 1 {
            let head_qdt = if self.lm_head.quant_weight().is_some_and(|w| w.is_a16()) {
                None
            } else {
                self.lm_head.quant_dtype()
            };
            let (normed, pq) =
                rms_norm_quant(&last_in, &self.final_norm, self.config.rms_norm_eps, head_qdt)?;
            match pq {
                Some((p, sc, _)) => {
                    let lg = prof(dev, "lm_head", || self.lm_head.forward_prequant(&p, &sc, 1, normed.dtype()))?;
                    self.head_epilogue(lg)?
                }
                None => self.lm_head_forward(&normed)?,
            }
        } else {
            let normed = prof(dev, "rms_norm", || rms_norm(&hidden, &self.final_norm, self.config.rms_norm_eps)).coerr()?;
            let last = normed.narrow(1, 0, 1).coerr()?.squeeze(1).coerr()?;
            self.lm_head_forward(&last)?
        };
        prof(dev, "logits_copy", || state.logits.copy_from(&logits)).coerr()?;
        Ok(None)
    }

    fn head_epilogue(&self, logits: Tensor) -> Result<Tensor, ModelError> {
        let scale = self.config.logit_scale.unwrap_or(1.0);
        let cap = self.config.logit_softcap.unwrap_or(0.0);
        if scale == 1.0 && cap <= 0.0 {
            return Ok(logits);
        }
        logits.logit_scale_softcap(scale, cap).coerr()
    }

    /// Годится ли блок для слитого device-пути (`forward_block_fused`):
    /// BF16-счёт, полное внимание с квант-проекциями одного формата
    /// (MXFP8|NVFP4), плотный MLP NVFP4 с gelu_tanh, плотный BF16-KV, у
    /// MoE-ветки — слитый путь. Qwen/Muse (silu, F16) остаются на прежнем.
    /// Годится ли блок для слитого шага Qwen-гибрида (`forward_block_fused_hybrid`):
    /// счёт F16 (GDN-ядро декода F16-нативное), FP4 MMA, без сэндвич-норм, PLE
    /// и множителя слоя; FFN — Qwen-MoE с готовым слитым путём; линейное
    /// внимание — с квантованными проекциями одного формата (полное внимание
    /// идёт прежним device-путём, слитыми остаются хвост и MoE).
    fn fused_hybrid_ok(&self, blk: &Block) -> bool {
        if self.dtype != DType::F16 || !self.native_fp4() {
            return false;
        }
        if blk.post_attn_norm.is_some() || blk.post_mlp_norm.is_some() || blk.ple.is_some() || blk.layer_scalar.is_some_and(|a| a != 1.0) {
            return false;
        }
        if self.config.hidden_size % 32 != 0 || blk.moe.is_some() {
            return false;
        }
        let ffn_ok = match &blk.mlp {
            Ffn::Moe(m) => m.fused_qwen_ready() || m.fused_offload_ready(),
            // Плотный silu-MLP NVFP4 (Qwen3.5/3.6/3.8): gate|up одним GEMV,
            // silu с квантом, down — три запуска вместо восьми.
            Ffn::Dense(mlp) => {
                mlp.activation == Activation::Silu
                    && mlp.gate_proj.quant_dtype() == Some(DType::NVFP4)
                    && mlp.up_proj.quant_dtype() == Some(DType::NVFP4)
                    && mlp.down_proj.quant_dtype() == Some(DType::NVFP4)
                    && mlp.gate_proj.quant_weight().map(|w| w.n()) == mlp.up_proj.quant_weight().map(|w| w.n())
            }
        };
        if !ffn_ok {
            return false;
        }
        match &blk.mixer {
            Mixer::Linear(la) => la.fused_fmt().is_some(),
            Mixer::Full(_) => true,
            Mixer::Conv(_) => false,
        }
    }

    /// Шаг декода блока Qwen-гибрида слитыми ядрами (F16). Линейное внимание:
    /// квант-пара входа (от хвоста прошлого слоя либо из `h`) → групповые
    /// GEMV четырёх проекций (двумя запусками: до трёх весов на запуск) →
    /// ядро GDN-шага → `out_proj`. Полное внимание — прежний device-путь.
    /// Хвост после внимания одним ядром: residual + норма входа FFN сразу в
    /// трёх видах — NVFP4-пара для экспертов, пара формата shared-эксперта и
    /// F16-строка для роутера. MoE: логиты роутера вместе с логитом sigmoid-
    /// гейта shared-эксперта (одна матрица `[E + 1, H]`), gate|up shared одним
    /// GEMV, silu·up + top-k одним ядром, `down` shared, эксперты — индексный
    /// GEMV gate|up, silu с квантом, индексный GEMV down с f32-суммой; хвост
    /// FFN: `hidden += acc + shared·sigmoid(gate)` и норма входа следующего
    /// слоя (строка и MXFP8-пара под его MXFP8-проекции). ~14 запусков на слой
    /// против ~45 у поэлементного пути.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn forward_block_fused_hybrid(
        &self,
        blk: &Block,
        next_blk: Option<&Block>,
        h: &Tensor,
        h_pair: Option<(Tensor, Tensor)>,
        hidden: &Tensor,
        cache: &mut LayerCache,
        state: &mut DecodeState,
    ) -> Result<(Tensor, Option<Tensor>, Option<(Tensor, Tensor)>), ModelError> {
        use synaptix_core::tensor::decode_fused::{DecOut, DecOutFmt};
        let dev = self.device;
        let hsz = self.config.hidden_size;
        let hidden_row = hidden.reshape(vec![1usize, hsz]).coerr()?;
        let h_row = h.reshape(vec![1usize, hsz]).coerr()?;

        // ── внимание ──
        let attn_out = match &blk.mixer {
            Mixer::Conv(_) => return Err(ModelError::Forward("short-conv: слитый путь гибрида не поддержан".into())),
            Mixer::Linear(la) => {
                let fmt = la.fused_fmt().ok_or_else(|| missing("fused_fmt"))?;
                let st = match cache {
                    LayerCache::Linear(s) => s,
                    LayerCache::Full(_) | LayerCache::Conv(_) => return Err(ModelError::Shape("linear layer got full cache".into())),
                };
                if st.conv_state_dev.is_none() || st.ssm_state_dev.is_none() {
                    st.sync_to_device(dev, la.conv_dim, la.conv_k, la.num_v_heads, la.dk, la.dv).coerr()?;
                }
                let pair = match h_pair {
                    Some(p) => p,
                    None => prof(dev, "attn_quant", || match fmt {
                        DType::MXFP8 => h_row.mxfp8_quantize_act(),
                        _ => h_row.nvfp4_quantize_act(),
                    })
                    .coerr()?,
                };
                let w_qkv = la.in_proj_qkv.quant_weight().ok_or_else(|| missing("in_proj_qkv quant"))?;
                let w_z = la.in_proj_z.quant_weight().ok_or_else(|| missing("in_proj_z quant"))?;
                let w_a = la.in_proj_a.quant_weight().ok_or_else(|| missing("in_proj_a quant"))?;
                let w_b = la.in_proj_b.quant_weight().ok_or_else(|| missing("in_proj_b quant"))?;
                let (p1, _) = prof(dev, "lin_in_qkv", || {
                    Tensor::dec_gemv_grouped(&[w_qkv, w_z, w_a], &pair.0, &pair.1, DType::F16, None)
                })
                .coerr()?;
                let (p2, _) = prof(dev, "lin_in_b", || Tensor::dec_gemv_grouped(&[w_b], &pair.0, &pair.1, DType::F16, None)).coerr()?;
                let nv = la.num_v_heads;
                let qkv = p1.narrow(1, 0, la.conv_dim).coerr()?;
                let z = p1.narrow(1, la.conv_dim, la.value_dim).coerr()?;
                let a = p1.narrow(1, la.conv_dim + la.value_dim, nv).coerr()?;
                let conv_w = la.conv_w_dev.as_ref().ok_or_else(|| missing("conv_w_dev"))?;
                let a_log = la.a_log_dev.as_ref().ok_or_else(|| missing("a_log_dev"))?;
                let dt_bias = la.dt_bias_dev.as_ref().ok_or_else(|| missing("dt_bias_dev"))?;
                let norm_w = la.norm_w_f16.as_ref().ok_or_else(|| missing("norm_w_f16"))?;
                let cs = st.conv_state_dev.as_mut().ok_or_else(|| missing("conv_state_dev"))?;
                let ss = st.ssm_state_dev.as_mut().ok_or_else(|| missing("ssm_state_dev"))?;
                let out = prof(dev, "lin_gdr_step", || {
                    qkv.linear_attn_decode_step(
                        conv_w, &a, &p2, dt_bias, a_log, &z, norm_w, cs, ss,
                        la.num_k_heads, la.num_v_heads, la.dk, la.dv, la.conv_k,
                        la.q_scale, la.rms_eps, false,
                    )
                })
                .coerr()?;
                prof(dev, "lin_oproj", || la.out_proj.forward(&out))?
            }
            Mixer::Full(fa) => {
                if fa.fused_hybrid_ready(dev, self.block_kv_fmt(fa)) {
                    let fmt = fa.hybrid_fused_fmt().ok_or_else(|| missing("hybrid_fused_fmt"))?;
                    let pair = match h_pair {
                        Some(p) => p,
                        None => prof(dev, "attn_quant", || match fmt {
                            DType::MXFP8 => h_row.mxfp8_quantize_act(),
                            _ => h_row.nvfp4_quantize_act(),
                        })
                        .coerr()?,
                    };
                    fa.forward_decode_fused(FusedIn::Pair(&pair), cache, state, DType::F16)?
                } else {
                    let cache_idx_out = fa.forward_decode_dev(h, cache, state)?;
                    cache_idx_out.reshape(vec![1usize, hsz]).coerr()?
                }
            }
        };
        let attn_out = attn_out.reshape(vec![1usize, hsz]).coerr()?;

        let next = next_blk.map(|nb| {
            let want_mx = self.fused_hybrid_ok(nb)
                && match &nb.mixer {
                    Mixer::Linear(la) => la.fused_fmt() == Some(DType::MXFP8),
                    Mixer::Conv(_) => false,
                    Mixer::Full(fa) => {
                        fa.fused_hybrid_ready(dev, self.block_kv_fmt(fa)) && fa.hybrid_fused_fmt() == Some(DType::MXFP8)
                    }
                };
            (&nb.pre_attn_norm, true, want_mx)
        });

        // ── плотный silu-MLP: norm → gate|up → silu·up (NVFP4) → down → хвост ──
        let m = match &blk.mlp {
            Ffn::Moe(m) => m,
            Ffn::Dense(mlp) => {
                let outs: [(&Tensor, DecOutFmt); 1] = [(&blk.pre_mlp_norm, DecOutFmt::Nvfp4)];
                let (hidden2, tails) = prof(dev, "attn_tail", || {
                    attn_out.dec_attn_tail(None, &hidden_row, &outs, blk.post_eps, blk.rms_eps)
                })
                .coerr()?;
                let (mp, ms) = tails[0].pair().ok_or_else(|| missing("пара MLP"))?;
                let gate = mlp.gate_proj.quant_weight().ok_or_else(|| missing("gate NVFP4"))?;
                let up = mlp.up_proj.quant_weight().ok_or_else(|| missing("up NVFP4"))?;
                let down = mlp.down_proj.quant_weight().ok_or_else(|| missing("down NVFP4"))?;
                let inter = gate.n();
                let (gu, _) = prof(dev, "mlp_gate_up", || Tensor::dec_gemv_grouped(&[gate, up], mp, ms, DType::F16, None)).coerr()?;
                let (dp, ds, _) = prof(dev, "mlp_act", || {
                    Tensor::dec_geglu_quant_nvfp4((&gu, 0), (&gu, inter), 2 * inter, 1, inter, true, None)
                })
                .coerr()?;
                let (dense, _) = prof(dev, "mlp_down", || Tensor::dec_gemv_grouped(&[down], &dp, &ds, DType::F16, None)).coerr()?;
                let (hidden3, next_h, next_mx) = prof(dev, "ffn_tail", || {
                    dense.dec_ffn_tail(None, None, &hidden2, None, None, None, 1.0, next, blk.post_eps, blk.rms_eps)
                })
                .coerr()?;
                let hidden3 = hidden3.reshape(vec![1usize, 1, hsz]).coerr()?;
                let next_h = match next_h {
                    Some(t) => Some(t.reshape(vec![1usize, 1, hsz]).coerr()?),
                    None => None,
                };
                return Ok((hidden3, next_h, next_mx));
            }
        };

        // ── хвост после внимания: residual + норма входа FFN в трёх видах ──
        let (sh_gate, sh_up, _) = m.shared_quant().ok_or_else(|| missing("shared expert quant"))?;
        let sh_fmt = match sh_gate.dtype() {
            DType::MXFP8 => DecOutFmt::Mxfp8,
            _ => DecOutFmt::Nvfp4,
        };
        let outs: [(&Tensor, DecOutFmt); 3] = [
            (&blk.pre_mlp_norm, DecOutFmt::Nvfp4),
            (&blk.pre_mlp_norm, sh_fmt),
            (&blk.pre_mlp_norm, DecOutFmt::Bf16),
        ];
        let (hidden2, tails) = prof(dev, "attn_tail", || {
            attn_out.dec_attn_tail(None, &hidden_row, &outs, blk.post_eps, blk.rms_eps)
        })
        .coerr()?;
        let (ep, es) = tails[0].pair().ok_or_else(|| missing("пара экспертов"))?;
        let (sp, ss) = tails[1].pair().ok_or_else(|| missing("пара shared"))?;
        let router_in = match &tails[2] {
            DecOut::Bf16(t) => t,
            DecOut::Quant(..) | DecOut::QuantScaled(..) => unreachable!(),
        };

        // ── MoE: роутер (+ логит гейта shared), shared gate|up, silu + top-k ──
        let cfg = m.config();
        let (e, k, inter) = (cfg.num_experts, cfg.num_experts_per_tok, cfg.moe_intermediate_size);
        let sh_inter = cfg.shared_intermediate_size;
        let router_gate = m.router_with_gate().ok_or_else(|| missing("router_gate"))?;
        let logits = prof(dev, "moe_router", || router_in.dec_router_logits(router_gate)).coerr()?;
        let logits_e = logits.narrow(0, 0, e).coerr()?;
        let (gu_sh, _) = prof(dev, "moe_shared_gate_up", || {
            Tensor::dec_gemv_grouped(&[sh_gate, sh_up], sp, ss, DType::F16, None)
        })
        .coerr()?;
        let (h_sh, topk) = prof(dev, "moe_act", || {
            Tensor::dec_geglu((&gu_sh, 0), (&gu_sh, sh_inter), 2 * sh_inter, 1, sh_inter, true, Some((&logits_e, None, k, hsz)))
        })
        .coerr()?;
        let (idx, w, mut acc) = topk.ok_or_else(|| missing("top-k"))?;
        let sh_down = m.shared_down().ok_or_else(|| missing("shared down"))?;
        let dense = prof(dev, "moe_shared_down", || sh_down.forward(&h_sh))?;
        let dense = dense.reshape(vec![1usize, hsz]).coerr()?;

        // ── эксперты: индексный GEMV gate|up, silu с квантом, down с f32-суммой ──
        let tabs = prof(dev, "moe_experts_tables", || m.fused_expert_tables(&idx))?;
        let (gate_up, down) = tabs.tables();
        let ferr = |e: SynaptixError| ModelError::Forward(format!("MoE слитый путь: {e}"));
        let gu = prof(dev, "moe_experts_gate_up", || gate_up.gemv_indexed_rows(&idx, ep, es, false, DType::F16)).map_err(ferr)?;
        let (hp, hs, _) = prof(dev, "moe_experts_act", || {
            Tensor::dec_geglu_quant_nvfp4((&gu, 0), (&gu, inter), 2 * inter, k, inter, true, None)
        })
        .map_err(ferr)?;
        prof(dev, "moe_experts_down", || down.gemv_indexed_accumulate(&idx, &hp, &hs, true, &w, &mut acc)).map_err(ferr)?;

        // ── хвост FFN: hidden += acc + shared·sigmoid(gate), норма входа следующего слоя ──
        let (hidden3, next_h, next_mx) = prof(dev, "ffn_tail", || {
            dense.dec_ffn_tail(Some(&acc), Some((&logits, e)), &hidden2, None, None, None, 1.0, next, blk.post_eps, blk.rms_eps)
        })
        .coerr()?;
        let hidden3 = hidden3.reshape(vec![1usize, 1, hsz]).coerr()?;
        let next_h = match next_h {
            Some(t) => Some(t.reshape(vec![1usize, 1, hsz]).coerr()?),
            None => None,
        };
        Ok((hidden3, next_h, next_mx))
    }

    fn fused_block_ok(&self, blk: &Block) -> bool {
        // KV проверяется по факту у слоя (политика может просить MXFP8, а
        // Gemma-4 его не получает ни на одном слое).
        if self.dtype != DType::BF16 {
            return false;
        }
        // Групповые GEMV и geglu+квант этого пути — на FP4 MMA; без неё
        // (Ada и ниже) — `fused_block_dense_ok`.
        if !self.native_fp4() {
            return false;
        }
        let Mixer::Full(fa) = &blk.mixer else { return false };
        let fmt = fa.q_proj.quant_dtype();
        if !matches!(fmt, Some(DType::MXFP8) | Some(DType::NVFP4)) {
            return false;
        }
        if fa.k_proj.quant_dtype() != fmt || fa.o_proj.quant_dtype() != fmt {
            return false;
        }
        if let Some(v) = &fa.v_proj {
            if v.quant_dtype() != fmt {
                return false;
            }
        }
        let kv_fmt = self.block_kv_fmt(fa);
        if (fa.attn_output_gate || kv_fmt != 0)
            && !Tensor::dec_flash_gqa_supported(self.device, fa.head_dim, fa.num_heads / fa.num_kv_heads.max(1), kv_fmt)
        {
            return false;
        }
        if fa.head_dim % 32 != 0 || fa.head_dim > 1024 {
            return false;
        }
        let Some(mlp) = blk.mlp.dense() else { return false };
        if !matches!(mlp.activation, Activation::GeluTanh | Activation::Silu)
            || mlp.gate_proj.quant_dtype() != Some(DType::NVFP4)
            || mlp.up_proj.quant_dtype() != Some(DType::NVFP4)
            || mlp.down_proj.quant_dtype() != Some(DType::NVFP4)
            || mlp.gate_proj.quant_weight().map(|w| w.n()) != mlp.up_proj.quant_weight().map(|w| w.n())
        {
            return false;
        }
        if let Some(m) = &blk.moe {
            if !m.ffn.fused_ready() {
                return false;
            }
        }
        self.config.hidden_size % 32 == 0
    }

    /// Есть ли у карты модели FP4 MMA (Blackwell) — условие нативного
    /// слитого слоя.
    fn native_fp4(&self) -> bool {
        synaptix_core::backend::registry::backend_for(self.device)
            .map(|b| b.quant_native(DType::NVFP4, self.device))
            .unwrap_or(false)
    }

    /// Годится ли блок для слитого пути без FP4 MMA (Ada и ниже): те же
    /// ядра хвостов и подготовки внимания, но активации — bf16-строки, а
    /// GEMV — портируемые (любой квант-формат весов): групповой q|k|v и
    /// gate|up, индексные эксперты с f32-суммой.
    fn fused_block_dense_ok(&self, blk: &Block) -> bool {
        if self.dtype != DType::BF16 || self.native_fp4() {
            return false;
        }
        let Mixer::Full(fa) = &blk.mixer else { return false };
        let Some(fmt) = fa.q_proj.quant_dtype() else { return false };
        if fa.k_proj.quant_dtype() != Some(fmt) || fa.o_proj.quant_dtype().is_none() {
            return false;
        }
        if let Some(v) = &fa.v_proj {
            if v.quant_dtype() != Some(fmt) {
                return false;
            }
        }
        if fa.attn_output_gate || fa.head_dim % 32 != 0 || fa.head_dim > 1024 {
            return false;
        }
        let Some(mlp) = blk.mlp.dense() else { return false };
        let (g, u) = (mlp.gate_proj.quant_weight(), mlp.up_proj.quant_weight());
        let (Some(g), Some(u)) = (g, u) else { return false };
        if mlp.activation != Activation::GeluTanh
            || g.dtype() != u.dtype()
            || g.n() != u.n()
            || g.n() % 32 != 0
            || mlp.down_proj.quant_weight().is_none()
        {
            return false;
        }
        if let Some(m) = &blk.moe {
            if !m.ffn.fused_dense_ready() {
                return false;
            }
        }
        self.config.hidden_size % 32 == 0
    }

    /// Слой декода слитыми ядрами (см. `llm_decode.cu`): внимание —
    /// групповой GEMV q/k/v, нормы голов + RoPE + запись KV одним ядром,
    /// flash, `o_proj`; хвост после внимания с квант-эпилогами; плотный MLP —
    /// групповой gate/up, geglu+квант, down; MoE — четыре ядра; хвост FFN с
    /// нормой входа следующего слоя. ~14 ядер на слой против ~74.
    ///
    /// Возвращает `(hidden, h_next_bf16, h_next_pair)`: bf16-вход следующего
    /// слоя и/или его квант-пара (формат внимания следующего блока).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn forward_block_fused(
        &self,
        blk: &Block,
        next_blk: Option<&Block>,
        h: &Tensor,
        h_pair: Option<(Tensor, Tensor)>,
        hidden: &Tensor,
        cache: &mut LayerCache,
        state: &mut DecodeState,
        dense: bool,
    ) -> Result<(Tensor, Option<Tensor>, Option<(Tensor, Tensor)>), ModelError> {
        use synaptix_core::tensor::decode_fused::{DecOut, DecOutFmt};
        if dense {
            return self.forward_block_fused_dense(blk, next_blk, h, hidden, cache, state);
        }
        let dev = self.device;
        let hsz = self.config.hidden_size;
        let Mixer::Full(fa) = &blk.mixer else {
            return Err(ModelError::Forward("forward_block_fused: не полное внимание".into()));
        };
        let attn_fmt = fa.q_proj.quant_dtype().unwrap_or(DType::MXFP8);
        let hidden_row = hidden.reshape(vec![1usize, hsz]).coerr()?;

        let attn_a16 = fa.q_proj.quant_weight().is_some_and(|w| w.is_a16());
        let attn_out = if attn_a16 {
            let hr = h.reshape(vec![1usize, hsz]).coerr()?;
            fa.forward_decode_fused(FusedIn::Dense(&hr), cache, state, DType::BF16)?
        } else {
            let pair = match h_pair {
                Some(p) => p,
                None => {
                    let hr = h.reshape(vec![1usize, hsz]).coerr()?;
                    prof(dev, "attn_quant", || match attn_fmt {
                        DType::MXFP8 => hr.mxfp8_quantize_act(),
                        _ => hr.nvfp4_quantize_act(),
                    })
                    .coerr()?
                }
            };
            fa.forward_decode_fused(FusedIn::Pair(&pair), cache, state, DType::BF16)?
        };

        let mlp_prescale = blk
            .mlp
            .dense()
            .and_then(|m| m.gate_proj.quant_weight())
            .is_some_and(|w| w.dtype() == DType::NVFP4 && w.has_global() && !w.is_a16());
        let mlp_in_fmt = if mlp_prescale {
            DecOutFmt::Nvfp4Prescale(2688.0)
        } else {
            DecOutFmt::Nvfp4
        };
        let mut outs: Vec<(&Tensor, DecOutFmt)> = vec![(&blk.pre_mlp_norm, mlp_in_fmt)];
        if let Some(m) = &blk.moe {
            outs.push((&m.pre_norm, DecOutFmt::Nvfp4));
            outs.push((&m.router_norm, DecOutFmt::Bf16));
        }
        let (hidden2, mut tails) = prof(dev, "attn_tail", || {
            attn_out.dec_attn_tail(blk.post_attn_norm.as_ref(), &hidden_row, &outs, blk.post_eps, blk.rms_eps)
        })
        .coerr()?;

        let router_in = match &blk.moe {
            Some(_) => match tails.pop() {
                Some(DecOut::Bf16(t)) => Some(t),
                _ => unreachable!(),
            },
            None => None,
        };
        let (dense, topk) = {
            let (mp, ms, mlp_rs) = match &tails[0] {
                DecOut::Quant(p, s) => (p, s, None),
                DecOut::QuantScaled(p, s, rs) => (p, s, Some(rs)),
                _ => unreachable!(),
            };
            let mlp = blk.mlp.dense().expect("слитый путь: плотный MLP");
            let gate = mlp.gate_proj.quant_weight().expect("gate NVFP4");
            let up = mlp.up_proj.quant_weight().expect("up NVFP4");
            let inter = gate.n();
            let router = match (&blk.moe, &router_in) {
                (Some(m), Some(rin)) => Some((m.ffn.router_weight(), rin)),
                _ => None,
            };
            let (gu, logits) = prof(dev, "mlp_gate_up", || {
                Tensor::dec_gemv_grouped_scaled(&[gate, up], mp, ms, mlp_rs, DType::BF16, router)
            })
            .coerr()?;
            let topk_req = match (&blk.moe, &logits) {
                (Some(m), Some(lg)) => Some((lg, m.ffn.per_expert_scale_dev(), m.ffn.top_k(), hsz)),
                _ => None,
            };
            let down = mlp.down_proj.quant_weight().expect("down NVFP4");
            if mlp.activation == Activation::Silu && down.has_global() && !down.is_a16() && topk_req.is_none() {
                let (dp, ds, drs) =
                    prof(dev, "mlp_act", || gu.dec_silu_mul_quant_nvfp4_prescale(inter, 2688.0)).coerr()?;
                let (dense, _) = prof(dev, "mlp_down", || {
                    Tensor::dec_gemv_grouped_scaled(&[down], &dp, &ds, Some(&drs), DType::BF16, None)
                })
                .coerr()?;
                (dense, None)
            } else {
                let (dp, ds, topk) = prof(dev, "mlp_act", || {
                    Tensor::dec_geglu_quant_nvfp4(
                        (&gu, 0),
                        (&gu, inter),
                        2 * inter,
                        1,
                        inter,
                        mlp.activation == Activation::Silu,
                        topk_req,
                    )
                })
                .coerr()?;
                let (dense, _) = prof(dev, "mlp_down", || {
                    Tensor::dec_gemv_grouped(&[down], &dp, &ds, DType::BF16, None)
                })
                .coerr()?;
                (dense, topk)
            }
        };

        // MoE-ветка: f32-аккумулятор взвешенных экспертов.
        let moe_acc = match (&blk.moe, topk) {
            (Some(m), Some((idx, w, mut acc))) => {
                let (ep, es) = match &tails[1] {
                    DecOut::Quant(p, s) => (p, s),
                    _ => unreachable!(),
                };
                prof(dev, "moe_dev", || m.ffn.forward_experts_fused((ep, es), &idx, &w, &mut acc))?;
                Some(acc)
            }
            _ => None,
        };

        // Хвост FFN: пост-нормы, residual, layer_scalar, норма входа следующего слоя.
        let next = next_blk.map(|nb| {
            let want_mx = matches!(&nb.mixer, Mixer::Full(f) if f.q_proj.quant_dtype() == Some(DType::MXFP8))
                && self.fused_block_ok(nb);
            // bf16-вход нужен всегда: обычному пути следующего слоя или квант
            // NVFP4 из него; MXFP8-паре он не нужен, но дешевле выдать оба.
            (&nb.pre_attn_norm, true, want_mx)
        });
        let (moe_w_dense, moe_w_moe) = match &blk.moe {
            Some(m) => (Some(&m.post_dense), Some(&m.post_moe)),
            None => (None, None),
        };
        let (hidden3, next_h, next_mx) = prof(dev, "ffn_tail", || {
            dense.dec_ffn_tail(
                moe_acc.as_ref(),
                None,
                &hidden2,
                moe_w_dense,
                moe_w_moe,
                blk.post_mlp_norm.as_ref(),
                blk.layer_scalar.unwrap_or(1.0),
                next,
                blk.post_eps,
                blk.rms_eps,
            )
        })
        .coerr()?;
        let hidden3 = hidden3.reshape(vec![1usize, 1, hsz]).coerr()?;
        let next_h = match next_h {
            Some(t) => Some(t.reshape(vec![1usize, 1, hsz]).coerr()?),
            None => None,
        };
        Ok((hidden3, next_h, next_mx))
    }

    /// Слитый слой без FP4 MMA (Ada и ниже), по устройству как
    /// [`Self::forward_block_fused`], но все активации — bf16-строки:
    /// групповой GEMV q|k|v, подготовка внимания, flash, `o_proj`; хвост
    /// внимания с bf16-выходами (MLP, эксперты, роутер); gate|up одним
    /// GEMV, логиты роутера, geglu + top-k, down; эксперты тремя ядрами; хвост
    /// FFN с нормой следующего слоя. ~14 ядер на слой против ~47.
    fn forward_block_fused_dense(
        &self,
        blk: &Block,
        next_blk: Option<&Block>,
        h: &Tensor,
        hidden: &Tensor,
        cache: &mut LayerCache,
        state: &mut DecodeState,
    ) -> Result<(Tensor, Option<Tensor>, Option<(Tensor, Tensor)>), ModelError> {
        use synaptix_core::tensor::decode_fused::{DecOut, DecOutFmt};
        let dev = self.device;
        let hsz = self.config.hidden_size;
        let Mixer::Full(fa) = &blk.mixer else {
            return Err(ModelError::Forward("forward_block_fused_dense: не полное внимание".into()));
        };
        let hidden_row = hidden.reshape(vec![1usize, hsz]).coerr()?;
        let h_row = h.reshape(vec![1usize, hsz]).coerr()?;
        let attn_out = fa.forward_decode_fused(FusedIn::Dense(&h_row), cache, state, DType::BF16)?;

        let mut outs: Vec<(&Tensor, DecOutFmt)> = vec![(&blk.pre_mlp_norm, DecOutFmt::Bf16)];
        if let Some(m) = &blk.moe {
            outs.push((&m.pre_norm, DecOutFmt::Bf16));
            outs.push((&m.router_norm, DecOutFmt::Bf16));
        }
        let (hidden2, tails) = prof(dev, "attn_tail", || {
            attn_out.dec_attn_tail(blk.post_attn_norm.as_ref(), &hidden_row, &outs, blk.post_eps, blk.rms_eps)
        })
        .coerr()?;
        let bf = |o: &DecOut| match o {
            DecOut::Bf16(t) => t.clone(),
            DecOut::Quant(..) | DecOut::QuantScaled(..) => unreachable!("dense: все выходы bf16"),
        };
        let mlp_in = bf(&tails[0]);

        let mlp = blk.mlp.dense().expect("слитый путь: плотный MLP");
        let gate = mlp.gate_proj.quant_weight().expect("gate quant");
        let up = mlp.up_proj.quant_weight().expect("up quant");
        let inter = gate.n();
        let gu = prof(dev, "mlp_gate_up", || Tensor::dec_gemv_grouped_dense(&[gate, up], &mlp_in)).coerr()?;
        let logits = match &blk.moe {
            Some(m) => {
                let rin = bf(&tails[2]);
                Some(prof(dev, "moe_router", || rin.dec_router_logits(m.ffn.router_weight())).coerr()?)
            }
            None => None,
        };
        let topk_req = match (&blk.moe, &logits) {
            (Some(m), Some(lg)) => Some((lg, m.ffn.per_expert_scale_dev(), m.ffn.top_k(), hsz)),
            _ => None,
        };
        let (act, topk) = prof(dev, "mlp_act", || {
            Tensor::dec_geglu((&gu, 0), (&gu, inter), 2 * inter, 1, inter, false, topk_req)
        })
        .coerr()?;
        let down = mlp.down_proj.quant_weight().expect("down quant");
        let dense = prof(dev, "mlp_down", || Tensor::dec_gemv_grouped_dense(&[down], &act)).coerr()?;

        let moe_acc = match (&blk.moe, topk) {
            (Some(m), Some((idx, w, mut acc))) => {
                let ein = bf(&tails[1]);
                prof(dev, "moe_dev", || m.ffn.forward_experts_fused_dense(&ein, &idx, &w, &mut acc))?;
                Some(acc)
            }
            _ => None,
        };

        let next = next_blk.map(|nb| (&nb.pre_attn_norm, true, false));
        let (moe_w_dense, moe_w_moe) = match &blk.moe {
            Some(m) => (Some(&m.post_dense), Some(&m.post_moe)),
            None => (None, None),
        };
        let (hidden3, next_h, _) = prof(dev, "ffn_tail", || {
            dense.dec_ffn_tail(
                moe_acc.as_ref(),
                None,
                &hidden2,
                moe_w_dense,
                moe_w_moe,
                blk.post_mlp_norm.as_ref(),
                blk.layer_scalar.unwrap_or(1.0),
                next,
                blk.post_eps,
                blk.rms_eps,
            )
        })
        .coerr()?;
        let hidden3 = hidden3.reshape(vec![1usize, 1, hsz]).coerr()?;
        let next_h = match next_h {
            Some(t) => Some(t.reshape(vec![1usize, 1, hsz]).coerr()?),
            None => None,
        };
        Ok((hidden3, next_h, None))
    }

    /// Аллоцирует [`PrefillState`] для фиксированного `chunk_size`. Все буферы
    /// device-резидентные и стабильно адресуемые → один capture валиден для всех
    /// последующих replay'ев (с разными ids/`pos_start`, обновляемыми через
    /// [`PrefillState::update`]).
    ///
    /// Доступно только для профилей, проходящих [`DecoderConfig::graph_prefill_ok`]
    /// (full-attn only, без hybrid). RoPE-таблицы дублируются (`[capacity,
    /// rotary_dim]`, dtype = compute) — формат, который ждёт `rope_apply_dev`.
    pub fn make_prefill_state(&self, chunk_size: usize) -> Result<PrefillState, ModelError> {
        if !self.config.graph_prefill_ok() {
            return Err(ModelError::Forward(
                "make_prefill_state: профиль не поддержан CUDA-graph prefill (sandwich/sliding/local-rope/hybrid)".into(),
            ));
        }
        if chunk_size == 0 {
            return Err(ModelError::Shape("make_prefill_state: chunk_size > 0".into()));
        }
        let dev = self.device;
        let input = Tensor::from_vec(vec![0u32; chunk_size], vec![1usize, chunk_size], dev).coerr()?;
        let pos_start = Tensor::from_vec(vec![0u32], vec![1usize], dev).coerr()?;
        let tcache_dev = Tensor::from_vec(vec![0u32], vec![1usize], dev).coerr()?;
        let cos = self.rope_global.cos();
        let sin = self.rope_global.sin();
        let rope_cos = Tensor::cat(&[cos, cos], 1).coerr()?.to_dtype(self.dtype).coerr()?;
        let rope_sin = Tensor::cat(&[sin, sin], 1).coerr()?.to_dtype(self.dtype).coerr()?;
        let logits =
            Tensor::zeros(vec![chunk_size, self.config.vocab_size], self.dtype, dev).coerr()?;
        let hidden =
            Tensor::zeros(vec![chunk_size, self.config.hidden_size], self.dtype, dev).coerr()?;
        Ok(PrefillState {
            chunk_size,
            input,
            pos_start,
            tcache_dev,
            rope_cos,
            rope_sin,
            logits,
            hidden,
        })
    }

    /// Device-резидентный prefill одного chunk'а (T = `state.chunk_size`). Аналог
    /// [`Self::forward_decode_dev`], но обрабатывает batch T токенов за один проход
    /// и пишет в KV `state.chunk_size` новых слотов. Все позиционно-зависимые
    /// параметры (RoPE start, KV append slot, активная длина KV для causal-mask
    /// flash-decode) — device-резидентные U32-буферы, обновляются между replay'ями
    /// через [`PrefillState::update`]. Один capture валиден для всех полных
    /// chunk'ов одного размера в пределах prefill'а.
    ///
    /// Главное упрощение vs план: kernel-сторона `rope_apply_dev`/`kv_append_dev`/
    /// `flash_attention_dev` уже T>1-aware — `t = idx % T_seq`, `pos = start_pos + t`,
    /// `q_pos = Tkv - Tq + ti`. Никаких kernel-правок не потребовалось.
    pub fn forward_prefill_dev(&self, state: &mut PrefillState, kv: &mut KvCache) -> Result<(), ModelError> {
        if self.lora_active() {
            return Err(ModelError::Forward("forward_prefill_dev: включён адаптер LoRA".into()));
        }
        if !self.config.graph_prefill_ok() {
            return Err(ModelError::Forward(
                "forward_prefill_dev: профиль не поддержан (sandwich/sliding/local-rope/hybrid)".into(),
            ));
        }
        let chunk = state.chunk_size;
        let ids_flat = state.input.reshape(vec![chunk]).coerr()?;
        let emb = self.embed_rows(&ids_flat)?;
        let mut hidden = emb.reshape(vec![1usize, chunk, self.config.hidden_size]).coerr()?;
        if let Some(scale) = self.embed_scale {
            hidden = hidden.mul_scalar(scale).coerr()?;
        }

        for (idx, blk) in self.blocks.iter().enumerate() {
            let residual = hidden.clone();
            let want_attn = match &blk.mixer {
                Mixer::Full(fa) => fa.q_proj.quant_dtype(),
                _ => None,
            };
            let (h, pq) = rms_norm_quant(&hidden, &blk.pre_attn_norm, blk.rms_eps, want_attn)?;
            let mixed = match &blk.mixer {
                Mixer::Full(fa) => fa
                    .forward_prefill_dev(&h, &mut kv.layers[idx], state, pq.as_ref())
                    .map_err(|e| ModelError::Forward(format!("prefill_dev full[{idx}]: {e}")))?,
                Mixer::Linear(la) => la
                    .forward_prefill_dev(&h, &mut kv.layers[idx])
                    .map_err(|e| ModelError::Forward(format!("prefill_dev linear[{idx}]: {e}")))?,
                Mixer::Conv(sc) => sc.forward(&h, &mut kv.layers[idx])?,
            };
            hidden = residual.add(&mixed).coerr()?;

            let residual2 = hidden.clone();
            let Ffn::Dense(mlp) = &blk.mlp else {
                return Err(ModelError::Forward("forward_prefill_dev: слой с экспертами не поддержан".into()));
            };
            let want_mlp = mlp.gate_proj.quant_dtype();
            let (h, pq2) = rms_norm_quant(&hidden, &blk.pre_mlp_norm, blk.rms_eps, want_mlp)?;
            let mlp_out = mlp.forward_pq(&h, pq2.as_ref())?;
            hidden = residual2.add(&mlp_out).coerr()?;
            if crate::ablit::is_active() {
                hidden = crate::ablit::apply_active(idx, hidden.clone())?;
            }
        }

        let trunk = hidden
            .contiguous()
            .coerr()?
            .reshape(vec![chunk, self.config.hidden_size])
            .coerr()?;
        state
            .hidden
            .copy_from(&trunk)
            .map_err(|e| ModelError::Forward(format!("prefill_dev hidden copy: {e}")))?;
        let normed = rms_norm(&hidden, &self.final_norm, self.config.rms_norm_eps).coerr()?;
        let rows = normed.reshape(vec![chunk, self.config.hidden_size]).coerr()?;
        let logits = self.lm_head.forward(&rows)?;
        state.logits.copy_from(&logits).coerr()?;
        Ok(())
    }
}

impl Mlp {
    fn forward(&self, h: &Tensor) -> Result<Tensor, ModelError> {
        self.forward_pq(h, None)
    }
    fn forward_pq(
        &self,
        h: &Tensor,
        pq: Option<&(Tensor, Tensor, DType)>,
    ) -> Result<Tensor, ModelError> {
        let dev = h.device();
        let calib = synaptix_core::quant::calib::active();
        if calib {
            self.calib_record_input(h)?;
        }
        let k = *h.dims().last().unwrap_or(&0);
        let m = if k > 0 { h.numel() / k } else { 0 };
        let both_ptq_hdmd = self.gate_proj.hadamard_spec().is_some()
            && self.up_proj.hadamard_spec().is_some()
            && self.gate_proj.quant_dtype() == Some(DType::Ggml(synaptix_core::quant::GgmlType::Ptq1_0))
            && self.up_proj.quant_dtype() == Some(DType::Ggml(synaptix_core::quant::GgmlType::Ptq1_0))
            && !self.gate_proj.has_lora()
            && !self.up_proj.has_lora();
        if m == 1 && self.activation == Activation::Silu && both_ptq_hdmd {
            if let (Some(xh), Some(wg), Some(wu)) = (
                hadamard_act_shared(h, &self.gate_proj),
                self.gate_proj.quant_weight(),
                self.up_proj.quant_weight(),
            ) {
                if let Ok(gated) = prof(dev, "mlp_swiglu", || xh.linear_quant_swiglu(wg, wu)) {
                    if calib {
                        let ferr = |e: SynaptixError| ModelError::Forward(format!("calib mlp: {e}"));
                        synaptix_core::quant::calib::record(&format!("{}.down_proj.weight", self.calib_prefix), &gated).map_err(ferr)?;
                    }
                    return prof(dev, "mlp_down", || self.down_proj.forward(&gated));
                }
            }
        }
        let nvfp4_prescale = self.gate_proj.quant_weight().is_some_and(|w| w.dtype() == DType::NVFP4 && w.has_global() && !w.is_a16())
            && self.up_proj.quant_weight().is_some_and(|w| w.dtype() == DType::NVFP4 && w.has_global() && !w.is_a16());
        let (gate, up) = if (m > 8 && both_ptq_hdmd) || nvfp4_prescale {
            let mut projs = prof(dev, "mlp_gate_up", || QLinear::forward_many(h, &[&self.gate_proj, &self.up_proj]))?;
            let up = projs.pop().unwrap();
            let gate = projs.pop().unwrap();
            (gate, up)
        } else {
            let act = pq.cloned().or_else(|| quant_act_shared(h, self.gate_proj.quant_dtype()));
            let hdmd = hadamard_act_shared(h, &self.gate_proj);
            let gate = proj_shared_hdmd(&self.gate_proj, h, &act, hdmd.as_ref(), dev, "mlp_gate")?;
            let up = proj_shared_hdmd(&self.up_proj, h, &act, hdmd.as_ref(), dev, "mlp_up")?;
            (gate, up)
        };
        if self.activation == Activation::Silu
            && !calib
            && gate.dtype() == DType::BF16
            && self.down_proj.quant_weight().is_some_and(|w| w.dtype() == DType::NVFP4 && w.has_global() && !w.is_a16())
            && !self.down_proj.has_lora()
        {
            if let Ok((p, s, rs)) = prof(dev, "mlp_act_quant", || gate.silu_mul_nvfp4_prescale_quant(&up, 2688.0)) {
                let lead = &gate.dims()[..gate.rank() - 1];
                let y = prof(dev, "mlp_down", || {
                    self.down_proj.forward_prequant_scaled(&p, &s, Some(&rs), m, gate.dtype())
                })?;
                let mut shape = lead.to_vec();
                shape.push(y.dims()[y.rank() - 1]);
                return y.reshape(shape).coerr();
            }
        }
        let gated = prof(dev, "mlp_act", || match self.activation {
            Activation::Silu => match gate.silu_and_mul(&up) {
                Ok(g) => Ok(g),
                Err(SynaptixError::Unsupported(_)) => {
                    Ok(gate.silu().coerr()?.mul(&up).coerr()?)
                }
                Err(e) => Err(ModelError::Forward(e.to_string())),
            },
            Activation::GeluTanh => Ok(gate.gelu_tanh().coerr()?.mul(&up).coerr()?),
            Activation::SwigluOai => {
                let lim = Activation::SWIGLU_OAI_LIMIT;
                let g = gate.clamp(-3.0e4, lim).coerr()?;
                let glu = g.mul_scalar(Activation::SWIGLU_OAI_ALPHA).coerr()?.sigmoid().coerr()?.mul(&g).coerr()?;
                Ok(up.clamp(-lim, lim).coerr()?.add_scalar(1.0).coerr()?.mul(&glu).coerr()?)
            }
            Activation::SiluClamp(lim) => {
                let lim = lim as f32;
                let g = gate.clamp(-3.0e38, lim).coerr()?;
                Ok(g.silu().coerr()?.mul(&up.clamp(-lim, lim).coerr()?).coerr()?)
            }
            Activation::Relu2Clamp(_) => Err(ModelError::Forward("плотный MLP с гейтом: relu²-активация без гейта не применима".into())),
        })?;
        if calib {
            let ferr = |e: SynaptixError| ModelError::Forward(format!("calib mlp: {e}"));
            synaptix_core::quant::calib::record(&format!("{}.down_proj.weight", self.calib_prefix), &gated).map_err(ferr)?;
        }
        prof(dev, "mlp_down", || self.down_proj.forward(&gated))
    }

    /// Калибровка: E[x²] входа gate/up и матрица связей входов под GPTQ
    /// (у `down` — только E[x²]: его вход шириной intermediate, матрица
    /// связей была бы в десятки раз больше). Вход у gate и up общий, поэтому
    /// матрица пишется под обоими именами.
    fn calib_record_input(&self, h: &Tensor) -> Result<(), ModelError> {
        use synaptix_core::quant::calib;
        let ferr = |e: SynaptixError| ModelError::Forward(format!("calib mlp: {e}"));
        for w in ["gate_proj", "up_proj"] {
            let name = format!("{}.{w}.weight", self.calib_prefix);
            calib::record(&name, h).map_err(ferr)?;
            calib::record_gram(&name, h).map_err(ferr)?;
        }
        Ok(())
    }
}

impl FullAttn {
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        h: &Tensor,
        cache: &mut LayerCache,
        past: usize,
        s: usize,
        batch: usize,
        rope: &RopeCache,
        kv_dtype: DType,
        device: Device,
        compute: DType,
        pad_bias: Option<&Tensor>,
        rope_pos: RopePositions,
        // Участки `[начало, конец)` в абсолютных позициях, внутри которых
        // внимание двустороннее (блоки картинки Gemma-4).
        bidi_spans: &[(usize, usize)],
    ) -> Result<Tensor, ModelError> {
        let kv = match cache {
            LayerCache::Full(k) => k,
            LayerCache::Linear(_) | LayerCache::Conv(_) => return Err(ModelError::Shape("full layer got linear cache".into())),
        };
        let (nh, nkv, hd) = (self.num_heads, self.num_kv_heads, self.head_dim);

        let (qg_raw, k_raw, v_raw) = if self.kv_shared {
            (prof(device, "attn_qproj", || self.q_proj.forward(h))?, None, None)
        } else if let Some(vp) = &self.v_proj {
            let mut projs = prof(device, "attn_qkv", || QLinear::forward_many(h, &[&self.q_proj, &self.k_proj, vp]))?;
            let v_r = projs.pop().unwrap();
            let k_r = projs.pop().unwrap();
            let q_r = projs.pop().unwrap();
            (q_r, Some(k_r), Some(v_r))
        } else {
            let mut projs = prof(device, "attn_qkv", || QLinear::forward_many(h, &[&self.q_proj, &self.k_proj]))?;
            let k_r = projs.pop().unwrap();
            let q_r = projs.pop().unwrap();
            (q_r, Some(k_r), None)
        };
        let qg = add_bias(qg_raw, &self.q_bias)?;
        let (q, gate) = if self.attn_output_gate {
            let qg = qg.reshape(vec![batch, s, nh, 2 * hd]).coerr()?;
            let q = qg.narrow(3, 0, hd).coerr()?.contiguous().coerr()?;
            let gate = qg.narrow(3, hd, hd).coerr()?.contiguous().coerr()?;
            (q, Some(gate))
        } else {
            (qg.reshape(vec![batch, s, nh, hd]).coerr()?, None)
        };
        let q = q.permute(vec![0, 2, 1, 3]).coerr()?.contiguous().coerr()?;
        let q = prof(device, "attn_qknorm", || apply_opt_head_norm(&q, self.q_norm.as_ref(), self.rms_eps))?;
        let q = prof(device, "attn_rope", || partial_rope(&q, rope, past, s, self.rotary_dim, hd, rope_pos).coerr())?;
        let kv_new = match k_raw {
            None => None,
            Some(kr) => {
                let k = add_bias(kr, &self.k_bias)?.reshape(vec![batch, s, nkv, hd]).coerr()?
                    .permute(vec![0, 2, 1, 3]).coerr()?.contiguous().coerr()?;
                let v = match v_raw {
                    Some(vr) => add_bias(vr, &self.v_bias)?
                        .reshape(vec![batch, s, nkv, hd]).coerr()?
                        .permute(vec![0, 2, 1, 3]).coerr()?.contiguous().coerr()?,
                    None => k.clone(),
                };
                let k = prof(device, "attn_qknorm", || apply_opt_head_norm(&k, self.k_norm.as_ref(), self.rms_eps))?;
                let v = prof(device, "attn_vnorm", || apply_opt_head_norm(&v, self.v_norm.as_ref(), self.rms_eps))?;
                let k = prof(device, "attn_rope", || partial_rope(&k, rope, past, s, self.rotary_dim, hd, rope_pos).coerr())?;
                Some((k, v))
            }
        };

        let new_len = past + s;
        let group = nh / nkv;
        // pad_bias (key-padding для энкодера) несовместим с flash (flash маскирует
        // только чисто-causal) → форсим sdpa-путь, где маску можно дополнить.
        let flash_eligible = self.use_flash
            && self.sliding_window.is_none()
            && pad_bias.is_none()
            && bidi_spans.is_empty();
        let _core_dev = device;
        // Квант KV — по фактическому dtype буфера слоя, а не по политике модели:
        // `make_kv_cache` держит MXFP8 только там, где кэш читает
        // flash_attention_mxfp8kv (full-attention + flash). Sliding-слои того же
        // прогона плотные, и ветка ниже для них — обычный `kv_append`.
        let kv_mxfp8 = kv.k.dtype() == DType::MXFP8;
        let kv_nvfp4 = kv.k.dtype() == DType::U8 && kv.k_scale.is_some();
        let attn = prof(_core_dev, "attn_core", || -> Result<Tensor, ModelError> {
        Ok(if kv_nvfp4 {
            if !flash_eligible {
                return Err(ModelError::Forward(format!(
                    "NVFP4 KV читается только flash-ядром: use_flash={} sliding={:?} pad_bias={}",
                    self.use_flash,
                    self.sliding_window,
                    pad_bias.is_some()
                )));
            }
            let KvCacheLayer { k: kc, v: vc, k_scale: ksc, v_scale: vsc, .. } = kv;
            if let Some((k, v)) = &kv_new {
                kc.kv_append_quant_nvfp4_inplace(ksc.as_mut().unwrap(), k, past).coerr()?;
                vc.kv_append_quant_nvfp4_inplace(vsc.as_mut().unwrap(), v, past).coerr()?;
            }
            let k_q = kc.narrow(2, 0, new_len).coerr()?;
            let v_q = vc.narrow(2, 0, new_len).coerr()?;
            let ks = ksc.as_ref().unwrap().narrow(2, 0, new_len).coerr()?;
            let vs = vsc.as_ref().unwrap().narrow(2, 0, new_len).coerr()?;
            q.flash_attention_nvfp4kv(&k_q, &v_q, &ks, &vs, self.attn_scale, true)
                .map_err(|e| ModelError::Forward(e.to_string()))?
        } else if kv_mxfp8 {
            if !flash_eligible {
                return Err(ModelError::Forward(format!(
                    "MXFP8 KV читается только flash-ядром (causal, без окна и key-padding): \
                     use_flash={} sliding={:?} pad_bias={}",
                    self.use_flash,
                    self.sliding_window,
                    pad_bias.is_some()
                )));
            }
            let KvCacheLayer { k: kc, v: vc, k_scale: ksc, v_scale: vsc, .. } = kv;
            if let Some((k, v)) = &kv_new {
                kc.kv_append_quant_mxfp8_inplace(ksc.as_mut().unwrap(), k, past).coerr()?;
                vc.kv_append_quant_mxfp8_inplace(vsc.as_mut().unwrap(), v, past).coerr()?;
            }
            let k_q = kc.narrow(2, 0, new_len).coerr()?;
            let v_q = vc.narrow(2, 0, new_len).coerr()?;
            // narrow по dim-2 (max_seq); блочная ось hd/32 — dim-3, не задета.
            let ks = ksc.as_ref().unwrap().narrow(2, 0, new_len).coerr()?;
            let vs = vsc.as_ref().unwrap().narrow(2, 0, new_len).coerr()?;
            if s <= 8 {
                attn_sparsity_probe(&q, kc, ksc.as_ref().unwrap(), new_len, self.attn_scale, nh, nkv, hd);
            }
            q.flash_attention_mxfp8kv(&k_q, &v_q, &ks, &vs, self.attn_scale, true)
                .map_err(|e| ModelError::Forward(e.to_string()))?
        } else {
            let cap = kv.k.dims()[2];
            let mut local_past = past - kv.start;
            if kv_new.is_some() && local_past + s > cap {
                let Some(w) = self.sliding_window else {
                    return Err(ModelError::Shape(format!(
                        "KV overflow: past {past} + s {s} > cap {cap}"
                    )));
                };
                let lo_global = (past + 1).saturating_sub(w);
                if lo_global <= kv.start || past + s - lo_global > cap {
                    return Err(ModelError::Shape(format!(
                        "ring KV: chunk s={s} не помещается (cap {cap}, окно {w}) — уменьшите prefill-chunk"
                    )));
                }
                let keep = past - lo_global;
                if keep > 0 {
                    let src = lo_global - kv.start;
                    let tk = kv.k.narrow(2, src, keep).coerr()?.contiguous().coerr()?;
                    let tv = kv.v.narrow(2, src, keep).coerr()?.contiguous().coerr()?;
                    kv.k.kv_append_inplace(&tk, 0).coerr()?;
                    kv.v.kv_append_inplace(&tv, 0).coerr()?;
                }
                kv.start = lo_global;
                kv.window = w;
                local_past = past - kv.start;
            }
            if let Some((k, v)) = &kv_new {
                kv.k.kv_append_inplace(k, local_past).coerr()?;
                kv.v.kv_append_inplace(v, local_past).coerr()?;
            }
            let local_len = local_past + s;
            let (att_lo, att_len) = match self.sliding_window {
                Some(w) => {
                    let lo_global = (past + 1).saturating_sub(w).max(kv.start);
                    (lo_global - kv.start, past + s - lo_global)
                }
                None => (0, local_len),
            };
            // T>1 на CUDA: FA-4 prefill ЧИТАЕТ preallocated KV как есть
            // (strided, активная длина — device-скаляр). Без этого путь ниже
            // отдаёт `flash_attention` narrow-view'ы, та отвечает
            // NonContiguous, и всё скатывается в SDPA с `repeat_kv`: на
            // каждый слой каждого чанка материализуются k_rep/v_rep размером
            // nh×Tkv×hd (на 6.6k контекста ≈160 МБ), пул с
            // RELEASE_THRESHOLD=MAX растёт с позицией и на 8k промпте
            // упирается в OOM при неизменном used.
            let dev_prefill = if s > 1
                && flash_eligible
                && self.sliding_window.is_none()
                && matches!(device, Device::Cuda(_))
                && matches!(kv.k.dtype(), DType::F16 | DType::BF16)
                && matches!(hd, 64 | 128 | 256 | 512)
            {
                let tc = Tensor::from_vec(vec![local_len as u32], vec![1usize], device).coerr()?;
                match q.flash_attention_prefill_dev(&kv.k, &kv.v, &tc, self.attn_scale, true) {
                    Ok(a) => Some(a),
                    Err(e) => {
                        if trace_prefill_mem() {
                            eprintln!("[FA4_PREFILL_SKIP] {e:?}");
                        }
                        match e {
                            SynaptixError::Unsupported(_) | SynaptixError::NonContiguous => None,
                            other => return Err(ModelError::Forward(other.to_string())),
                        }
                    }
                }
            } else {
                None
            };
            if let Some(a) = dev_prefill {
                return Ok(a);
            }
            // Sliding-слой на префилле (Gemma: голова 256, окно 1024): то же
            // оконное device-ядро, что и на декоде, — оно общее по числу
            // запросов (сетка по q-тайлам, causal и окно внутри). Без этого
            // слой уходил в SDPA: `repeat_kv` и матрица скоров nh×s×att_len в
            // F32 на каждый чанк — 35 мс на слой при 2048 токенах, 73 % всего
            // префилла Gemma-4.
            let dev_prefill_win = if s > 1
                && self.use_flash
                && pad_bias.is_none()
                && bidi_spans.is_empty()
                && matches!(device, Device::Cuda(_))
                && matches!(kv.k.dtype(), DType::F16 | DType::BF16)
                && matches!(hd, 128 | 256)
            {
                match self.sliding_window {
                    Some(w) => {
                        let tc = Tensor::from_vec(vec![local_len as u32], vec![1usize], device)
                            .coerr()?;
                        match q.flash_attention_window_dev(
                            &kv.k, &kv.v, &tc, self.attn_scale, (w - 1) as i32, true,
                        ) {
                            Ok(a) => Some(a),
                            Err(e @ (SynaptixError::Unsupported(_) | SynaptixError::NonContiguous)) => {
                                if trace_prefill_mem() {
                                    eprintln!("[FA_WIN_PREFILL_SKIP] {e:?}");
                                }
                                None
                            }
                            Err(e) => return Err(ModelError::Forward(e.to_string())),
                        }
                    }
                    None => None,
                }
            } else {
                None
            };
            if let Some(a) = dev_prefill_win {
                return Ok(a);
            }
            // Один запрос (декод): KV читается device-ядром прямо из
            // предвыделенного буфера, длина едет device-скаляром, окно
            // накладывает само ядро. Иначе слой уходил в sdpa: `narrow` по оси
            // времени даёт нераскладываемый вид, flash отвечал NonContiguous, и
            // на каждый слой каждого токена приходились repeat_kv (аллокация
            // плюс broadcast) и полтора десятка запусков — 0.28 мс на слой при
            // 0.02 мс работы.
            let dev_decode = if s == 1
                && self.use_flash
                && pad_bias.is_none()
                && bidi_spans.is_empty()
                && ((matches!(device, Device::Cuda(_)) && matches!(kv.k.dtype(), DType::F16 | DType::BF16))
                    || (device.is_cpu() && matches!(kv.k.dtype(), DType::F32 | DType::F16 | DType::BF16)))
            {
                let tc = Tensor::from_vec(vec![local_len as u32], vec![1usize], device).coerr()?;
                let r = match self.sliding_window {
                    Some(w) => q.flash_attention_window_dev(
                        &kv.k, &kv.v, &tc, self.attn_scale, (w - 1) as i32, true,
                    ),
                    None => q.flash_attention_dev(&kv.k, &kv.v, &tc, self.attn_scale, true),
                };
                match r {
                    Ok(a) => Some(a),
                    Err(e @ (SynaptixError::Unsupported(_) | SynaptixError::NonContiguous)) => {
                        if trace_decode() {
                            eprintln!("[DEC_FALLBACK] hd={hd} nh={nh} nkv={nkv} sw={:?} len={local_len} kv={:?}: {e:?}", self.sliding_window, kv.k.dtype());
                        }
                        None
                    }
                    Err(e) => return Err(ModelError::Forward(e.to_string())),
                }
            } else {
                None
            };
            if let Some(a) = dev_decode {
                return Ok(a);
            }
            let k_total = kv.k.narrow(2, att_lo, att_len).coerr()?;
            let v_total = kv.v.narrow(2, att_lo, att_len).coerr()?;
            let flash_win = self.sliding_window.is_some()
                && self.use_flash
                && pad_bias.is_none()
                && bidi_spans.is_empty()
                && hd == 128;
            let flashed = if flash_eligible {
                match q.flash_attention(&k_total, &v_total, self.attn_scale, true) {
                    Ok(a) => Some(a),
                    Err(SynaptixError::Unsupported(_)) | Err(SynaptixError::NonContiguous) => None,
                    Err(e) => return Err(ModelError::Forward(e.to_string())),
                }
            } else if flash_win {
                let w = self.sliding_window.unwrap();
                match q.flash_attention_window(&k_total, &v_total, self.attn_scale, (w - 1) as i32, true) {
                    Ok(a) => Some(a),
                    Err(SynaptixError::Unsupported(_)) | Err(SynaptixError::NonContiguous) => None,
                    Err(e) => return Err(ModelError::Forward(e.to_string())),
                }
            } else {
                None
            };
            match flashed {
                Some(a) => a,
                None => {
                    if trace_prefill_mem() {
                        eprintln!("[ATTN_FALLBACK] s={s} att_len={att_len} hd={hd} nh={nh} nkv={nkv} flash_eligible={flash_eligible} kv_dtype={kv_dtype:?} kv_buf={:?} sw={:?}", kv.k.dtype(), self.sliding_window);
                    }
                    let k_rep = repeat_kv(&k_total, group).coerr()?;
                    let v_rep = repeat_kv(&v_total, group).coerr()?;
                    let window = self.sliding_window;
                    // На одном запросе маска не нужна и со sliding-окном: срез
                    // [att_lo, att_lo+att_len) УЖЕ обрезан и причинностью, и
                    // окном, внутри него запрещённых ключей нет. Раньше сюда
                    // попадали все 25 sliding-слоёв, и каждый на каждый токен
                    // строил маску на хосте и вёз её на карту — 0.28 мс на слой.
                    if s == 1 && pad_bias.is_none() && bidi_spans.is_empty() {
                        scaled_dot_attention(&q, &k_rep, &v_rep, self.attn_scale, None).coerr()?
                    } else {
                        let past_rel = past - kv.start - att_lo;
                        // Абсолютная позиция ключа `j` = (kv.start + att_lo) + j,
                        // запроса `i` = past + i.
                        let key_base = kv.start + att_lo;
                        let mask = build_mask(
                            s, att_len, past_rel, window, device, compute, bidi_spans, past, key_base,
                        )
                        .coerr()?;
                        let mask = match pad_bias {
                            Some(pb) => mask.broadcast_add(pb).coerr()?,
                            None => mask,
                        };
                        scaled_dot_attention(&q, &k_rep, &v_rep, self.attn_scale, Some(&mask)).coerr()?
                    }
                }
            }
        })
        })?;

        let attn = attn.permute(vec![0, 2, 1, 3]).coerr()?.contiguous().coerr()?;
        let attn = match gate {
            Some(g) => attn.mul(&g.sigmoid().coerr()?).coerr()?,
            None => attn,
        };
        // LFM3: одно число на голову — sigmoid(gate_proj(h)) `[B, S, nh, 1]`
        let attn = match &self.head_gate {
            Some(gp) => {
                let g = gp.forward(h)?.reshape(vec![batch, s, nh, 1]).coerr()?.sigmoid().coerr()?;
                attn.broadcast_mul(&g).coerr()?
            }
            None => attn,
        };
        let attn = attn.reshape(vec![batch, s, nh * hd]).coerr()?;
        prof(device, "attn_oproj", || self.o_proj.forward(&attn))
    }

    /// Device-резидентный decode-шаг (T=1) для CUDA-graph. Как [`Self::forward`]
    /// при s=1, но: позиция/длина KV — device-резидентные (`state.pos_dev`/
    /// `tcache_dev`), RoPE и flash через `*_dev`-ядра. Поддерживает partial-RoPE
    /// (`rotary_dim < head_dim`), Q/K-norm и attn-output-gate. Без host round-trip.
    fn forward_decode_dev(
        &self,
        h: &Tensor,
        cache: &mut LayerCache,
        state: &DecodeState,
    ) -> Result<Tensor, ModelError> {
        let kvl = match cache {
            LayerCache::Full(k) => k,
            LayerCache::Linear(_) | LayerCache::Conv(_) => return Err(ModelError::Shape("full layer got linear cache".into())),
        };
        let dev = h.device();
        let b = h.dims()[0];
        let act = if self.q_proj.quant_weight().is_some_and(|w| w.is_a16() || (w.dtype() == DType::NVFP4 && w.has_global())) {
            None
        } else {
            quant_act_shared(h, self.q_proj.quant_dtype())
        };
        let hdmd = hadamard_act_shared(h, &self.q_proj);
        let (nh, nkv, hd) = (self.num_heads, self.num_kv_heads, self.head_dim);
        let qg = add_bias(proj_shared_hdmd(&self.q_proj, h, &act, hdmd.as_ref(), dev, "attn_qproj")?, &self.q_bias)?;
        let (q, gate) = if self.attn_output_gate {
            let qg = qg.reshape(vec![b, 1, nh, 2 * hd]).coerr()?;
            let q = qg.narrow(3, 0, hd).coerr()?.contiguous().coerr()?;
            let gate = qg.narrow(3, hd, hd).coerr()?.contiguous().coerr()?;
            (q, Some(gate))
        } else {
            (qg.reshape(vec![b, 1, nh, hd]).coerr()?, None)
        };
        let q = q.permute(vec![0, 2, 1, 3]).coerr()?.contiguous().coerr()?;
        let npu = matches!(dev, Device::Npu(_));
        let (rope_cos, rope_sin) = match (self.sliding_window, &state.rope_cos_local, &state.rope_sin_local) {
            (Some(_), Some(c), Some(s)) => (c, s),
            _ => (&state.rope_cos, &state.rope_sin),
        };
        let q = prof(dev, "attn_qknorm", || apply_opt_head_norm(&q, self.q_norm.as_ref(), self.rms_eps))?;
        let q = if self.rotary_dim > 0 {
            prof(dev, "attn_rope", || q.rope_apply_dev(rope_cos, rope_sin, &state.rope_pos_dev, self.rotary_dim)).coerr()?
        } else {
            q
        };
        let kv_new = if self.kv_shared {
            None
        } else {
            let k = add_bias(proj_shared_hdmd(&self.k_proj, h, &act, hdmd.as_ref(), dev, "attn_kproj")?, &self.k_bias)?
                .reshape(vec![b, 1, nkv, hd]).coerr()?.permute(vec![0, 2, 1, 3]).coerr()?.contiguous().coerr()?;
            let v = match self.v_proj.as_ref() {
                Some(vp) => add_bias(proj_shared_hdmd(vp, h, &act, hdmd.as_ref(), dev, "attn_vproj")?, &self.v_bias)?
                    .reshape(vec![b, 1, nkv, hd]).coerr()?.permute(vec![0, 2, 1, 3]).coerr()?.contiguous().coerr()?,
                None => k.clone(),
            };
            let k = prof(dev, "attn_qknorm", || apply_opt_head_norm(&k, self.k_norm.as_ref(), self.rms_eps))?;
            let v = prof(dev, "attn_vnorm", || apply_opt_head_norm(&v, self.v_norm.as_ref(), self.rms_eps))?;
            let k = if self.rotary_dim > 0 {
                prof(dev, "attn_rope", || k.rope_apply_dev(rope_cos, rope_sin, &state.rope_pos_dev, self.rotary_dim)).coerr()?
            } else {
                k
            };
            Some((k, v))
        };

        if let Some(w) = self.sliding_window {
            let (pos, len) = if npu { (&state.pos_dev, &state.tcache_dev) } else { (&state.ring_pos_dev, &state.ring_len_dev) };
            if let Some((k, v)) = &kv_new {
                prof(dev, "attn_kv_append", || -> Result<(), ModelError> {
                    kvl.k.kv_append_dev(k, pos).coerr()?;
                    kvl.v.kv_append_dev(v, pos).coerr()
                })?;
            }
            let attn = prof(dev, "attn_flash", || {
                q.flash_attention_window_dev(&kvl.k, &kvl.v, len, self.attn_scale, (w - 1) as i32, true)
            })
            .map_err(|e| ModelError::Forward(e.to_string()))?;
            let attn = attn.permute(vec![0, 2, 1, 3]).coerr()?.contiguous().coerr()?;
            let attn = match gate {
                Some(g) => prof(dev, "attn_gate", || attn.mul(&g.sigmoid()?)).coerr()?,
                None => attn,
            };
            let attn = self.apply_head_gate(attn, h, b, 1)?;
            let attn = attn.reshape(vec![b, 1, nh * hd]).coerr()?;
            return prof(dev, "attn_oproj", || self.o_proj.forward(&attn));
        }

        let attn = if kvl.k.dtype() == DType::U8 && kvl.k_scale.is_some() {
            let KvCacheLayer { k: kc, v: vc, k_scale: ksc, v_scale: vsc, .. } = kvl;
            if let Some((k, v)) = &kv_new {
                prof(dev, "attn_kv_append", || -> Result<(), ModelError> {
                    kc.kv_append_quant_nvfp4_dev(ksc.as_mut().unwrap(), k, &state.pos_dev).coerr()?;
                    vc.kv_append_quant_nvfp4_dev(vsc.as_mut().unwrap(), v, &state.pos_dev).coerr()
                })?;
            }
            prof(dev, "attn_flash", || q.flash_attention_nvfp4kv_dev(
                kc,
                vc,
                ksc.as_ref().unwrap(),
                vsc.as_ref().unwrap(),
                &state.tcache_dev,
                self.attn_scale,
                true,
            ))
            .map_err(|e| ModelError::Forward(e.to_string()))?
        } else if kvl.k.dtype() == DType::MXFP8 {
            let KvCacheLayer { k: kc, v: vc, k_scale: ksc, v_scale: vsc, .. } = kvl;
            if let Some((k, v)) = &kv_new {
                prof(dev, "attn_kv_append", || -> Result<(), ModelError> {
                    kc.kv_append_quant_mxfp8_dev(ksc.as_mut().unwrap(), k, &state.pos_dev).coerr()?;
                    vc.kv_append_quant_mxfp8_dev(vsc.as_mut().unwrap(), v, &state.pos_dev).coerr()
                })?;
            }
            prof(dev, "attn_flash", || q.flash_attention_mxfp8kv_dev(
                kc,
                vc,
                ksc.as_ref().unwrap(),
                vsc.as_ref().unwrap(),
                &state.tcache_dev,
                self.attn_scale,
                true,
            ))
            .map_err(|e| ModelError::Forward(e.to_string()))?
        } else {
            if let Some((k, v)) = &kv_new {
                prof(dev, "attn_kv_append", || -> Result<(), ModelError> {
                    kvl.k.kv_append_dev(k, &state.pos_dev).coerr()?;
                    kvl.v.kv_append_dev(v, &state.pos_dev).coerr()
                })?;
            }
            prof(dev, "attn_flash", || q.flash_attention_dev(&kvl.k, &kvl.v, &state.tcache_dev, self.attn_scale, true))
                .map_err(|e| ModelError::Forward(e.to_string()))?
        };
        let attn = attn.permute(vec![0, 2, 1, 3]).coerr()?.contiguous().coerr()?;
        let attn = match gate {
            Some(g) => prof(dev, "attn_gate", || attn.mul(&g.sigmoid()?)).coerr()?,
            None => attn,
        };
        let attn = self.apply_head_gate(attn, h, b, 1)?;
        let attn = attn.reshape(vec![b, 1, nh * hd]).coerr()?;
        prof(dev, "attn_oproj", || self.o_proj.forward(&attn))
    }

    /// LFM3: одно число на голову — `attn [B, S, nh, hd] ⊙ sigmoid(gate_proj(h)) [B, S, nh, 1]`.
    fn apply_head_gate(&self, attn: Tensor, h: &Tensor, b: usize, s: usize) -> Result<Tensor, ModelError> {
        match &self.head_gate {
            Some(gp) => {
                let g = gp.forward(h)?.reshape(vec![b, s, self.num_heads, 1]).coerr()?.sigmoid().coerr()?;
                attn.broadcast_mul(&g).coerr()
            }
            None => Ok(attn),
        }
    }

    /// Внимание декода слитыми ядрами: групповой GEMV q/k/v от готовой
    /// квант-пары, нормы голов + RoPE + запись K/V одним ядром (в кэш MXFP8 —
    /// с квантом при записи), flash GQA с выходным гейтом в слиянии, `o_proj`.
    /// `dtype` — тип активаций (bf16 у Gemma, f16 у гибридов Qwen).
    /// Возвращает выход `o_proj` `[1, nh·hd]`.
    fn forward_decode_fused(
        &self,
        input: FusedIn<'_>,
        cache: &mut LayerCache,
        state: &DecodeState,
        dtype: DType,
    ) -> Result<Tensor, ModelError> {
        let kvl = match cache {
            LayerCache::Full(k) => k,
            LayerCache::Linear(_) | LayerCache::Conv(_) => return Err(ModelError::Shape("full layer got linear cache".into())),
        };
        let dev = match input {
            FusedIn::Pair(p) => p.0.device(),
            FusedIn::Dense(x) => x.device(),
        };
        let (nh, nkv, hd) = (self.num_heads, self.num_kv_heads, self.head_dim);
        let q_w = self.q_proj.quant_weight().ok_or_else(|| missing("q_proj quant"))?;
        let k_w = self.k_proj.quant_weight().ok_or_else(|| missing("k_proj quant"))?;
        let v_w = match &self.v_proj {
            Some(v) => Some(v.quant_weight().ok_or_else(|| missing("v_proj quant"))?),
            None => None,
        };
        let mut groups = vec![q_w, k_w];
        if let Some(v) = v_w {
            groups.push(v);
        }
        let qkv = match input {
            FusedIn::Pair(pair) => {
                prof(dev, "attn_qkv", || Tensor::dec_gemv_grouped(&groups, &pair.0, &pair.1, dtype, None))
                    .coerr()?
                    .0
            }
            FusedIn::Dense(x) if q_w.dtype() == DType::NVFP4 && q_w.is_a16() => {
                prof(dev, "attn_qkv", || Tensor::dec_gemv_grouped(&groups, x, x, dtype, None))
                    .coerr()?
                    .0
            }
            FusedIn::Dense(x) => prof(dev, "attn_qkv", || Tensor::dec_gemv_grouped_dense(&groups, x)).coerr()?,
        };
        let (rope_cos, rope_sin) = match (self.sliding_window, &state.rope_cos_local, &state.rope_sin_local) {
            (Some(_), Some(c), Some(s)) => (c, s),
            _ => (&state.rope_cos, &state.rope_sin),
        };
        let kv_pos = if self.sliding_window.is_some() { &state.ring_pos_dev } else { &state.pos_dev };
        // Выходной гейт (Qwen3.5): q_proj даёт на голову [q | gate] — гейт
        // остаётся в буфере GEMV и применяется в слиянии flash.
        let q_stride = if self.attn_output_gate { 2 * hd } else { hd };
        let q_off = 0usize;
        let k_off = nh * q_stride;
        let v_off = k_off + nkv * hd;
        let kv_fmt: u8 = if kvl.k.dtype() == DType::MXFP8 {
            1
        } else if kvl.k.dtype() == DType::U8 && kvl.k_scale.is_some() {
            2
        } else {
            0
        };
        let KvCacheLayer { k: kc, v: vc, k_scale: ksc, v_scale: vsc, .. } = kvl;
        let q = prof(dev, "attn_prep", || {
            let scales = match (kv_fmt != 0, ksc.as_mut(), vsc.as_mut()) {
                (true, Some(ks), Some(vs)) => Some((ks, vs)),
                (true, _, _) => return Err(SynaptixError::Unsupported("квантованный KV без масштабов")),
                _ => None,
            };
            Tensor::dec_attn_prep(
                (&qkv, q_off),
                (&qkv, k_off),
                v_w.map(|_| (&qkv, v_off)),
                self.q_norm.as_ref(),
                self.k_norm.as_ref(),
                self.v_norm.is_some(),
                rope_cos,
                rope_sin,
                &state.rope_pos_dev,
                self.rotary_dim,
                kv_pos,
                kc,
                vc,
                scales,
                nh,
                nkv,
                hd,
                q_stride,
                self.rms_eps,
            )
        })
        .coerr()?;
        let gate = self.attn_output_gate.then_some((&qkv, hd, 2 * hd));
        let gqa = Tensor::dec_flash_gqa_supported(dev, hd, nh / nkv.max(1), kv_fmt);
        let o_mx = matches!(input, FusedIn::Pair(_)) && self.o_proj.quant_dtype() == Some(DType::MXFP8);
        if gqa {
            let (tkv, window, splits) = match self.sliding_window {
                Some(w) => (&state.ring_len_dev, Some(w), 8),
                None => (&state.tcache_dev, None, 32),
            };
            let kv_scales = match (kv_fmt != 0, ksc.as_ref(), vsc.as_ref()) {
                (true, Some(ks), Some(vs)) => Some((ks, vs)),
                _ => None,
            };
            let (attn, mx) = prof(dev, "attn_flash", || {
                q.dec_flash_gqa(kc, vc, kv_scales, tkv, self.attn_scale, window, splits, gate, !o_mx, o_mx)
            })
            .map_err(|e| ModelError::Forward(e.to_string()))?;
            if let Some((p, sc)) = mx {
                return prof(dev, "attn_oproj", || self.o_proj.forward_prequant(&p, &sc, 1, dtype));
            }
            let attn = attn.expect("строка-выход").reshape(vec![1usize, nh * hd]).coerr()?;
            return prof(dev, "attn_oproj", || self.o_proj.forward(&attn));
        }
        if kv_fmt != 0 || gate.is_some() {
            return Err(ModelError::Forward("слитое внимание: квантованный KV и выходной гейт требуют GQA-ядра".into()));
        }
        let attn = match self.sliding_window {
            Some(w) => prof(dev, "attn_flash", || {
                q.flash_attention_window_dev(kc, vc, &state.ring_len_dev, self.attn_scale, (w - 1) as i32, true)
            }),
            None => prof(dev, "attn_flash", || {
                q.flash_attention_dev(kc, vc, &state.tcache_dev, self.attn_scale, true)
            }),
        }
        .map_err(|e| ModelError::Forward(e.to_string()))?;
        let attn = attn.reshape(vec![1usize, nh * hd]).coerr()?;
        prof(dev, "attn_oproj", || self.o_proj.forward(&attn))
    }

    /// Формат квант-пары входа для слитого внимания гибрида: q/k/v одного
    /// формата (MXFP8/NVFP4), без смещений, с V, без sliding-окна и общего KV.
    fn hybrid_fused_fmt(&self) -> Option<DType> {
        let fmt = self.q_proj.quant_dtype()?;
        if !matches!(fmt, DType::MXFP8 | DType::NVFP4) {
            return None;
        }
        let same = self.k_proj.quant_dtype() == Some(fmt)
            && self.v_proj.as_ref().map(|v| v.quant_dtype()) == Some(Some(fmt))
            && self.o_proj.quant_dtype().is_some();
        let plain = self.q_bias.is_none()
            && self.k_bias.is_none()
            && self.v_bias.is_none()
            && self.sliding_window.is_none()
            && !self.kv_shared
            && self.use_flash;
        (same && plain).then_some(fmt)
    }

    /// Готов ли слой к слитому вниманию гибрида на этом устройстве (GQA-ядро
    /// для головы/группы и типа кэша).
    fn fused_hybrid_ready(&self, dev: Device, kv_fmt: u8) -> bool {
        self.hybrid_fused_fmt().is_some()
            && self.num_kv_heads > 0
            && Tensor::dec_flash_gqa_supported(dev, self.head_dim, self.num_heads / self.num_kv_heads, kv_fmt)
    }

    /// Device-резидентный prefill-шаг (T = `state.chunk_size`) для CUDA-graph.
    /// Структурно зеркалит [`Self::forward_decode_dev`]; отличия от decode:
    /// - `hidden` имеет форму `[1, T, hidden]` (T = chunk_size, decode = 1);
    /// - `rope_apply_dev`/`kv_append_dev`/`flash_attention_dev` обрабатывают T
    ///   токенов в одном launch'е (ядра уже `t = idx % T`-aware), позиция первого
    ///   токена — `state.pos_start`, активная длина KV для causal-mask —
    ///   `state.tcache_dev = pos_start + T`;
    /// - causal-mask в flash формируется автоматически по формуле
    ///   `q_pos[ti] = Tkv - T + ti = pos_start + ti`, q[ti] видит k[0..q_pos]
    ///   (т.е. себя и весь префикс).
    fn forward_prefill_dev(
        &self,
        h: &Tensor,
        cache: &mut LayerCache,
        state: &PrefillState,
        pq: Option<&(Tensor, Tensor, DType)>,
    ) -> Result<Tensor, ModelError> {
        let kvl = match cache {
            LayerCache::Full(k) => k,
            LayerCache::Linear(_) | LayerCache::Conv(_) => return Err(ModelError::Shape("full layer got linear cache".into())),
        };
        let (nh, nkv, hd) = (self.num_heads, self.num_kv_heads, self.head_dim);
        let t = state.chunk_size;
        let dev = h.device();
        // q/k/v шарят prequant из эпилога нормы или общий Адамар 1×.
        let act = pq.cloned();
        let hdmd = hadamard_act_shared(h, &self.q_proj);
        let qg = add_bias(proj_shared_hdmd(&self.q_proj, h, &act, hdmd.as_ref(), dev, "attn_qproj")?, &self.q_bias)?;
        let (q, gate) = if self.attn_output_gate {
            let qg = qg.reshape(vec![1, t, nh, 2 * hd]).coerr()?;
            let q = qg.narrow(3, 0, hd).coerr()?.contiguous().coerr()?;
            let gate = qg.narrow(3, hd, hd).coerr()?.contiguous().coerr()?;
            (q, Some(gate))
        } else {
            (qg.reshape(vec![1, t, nh, hd]).coerr()?, None)
        };
        let q = q.permute(vec![0, 2, 1, 3]).coerr()?.contiguous().coerr()?;
        let k = add_bias(proj_shared_hdmd(&self.k_proj, h, &act, hdmd.as_ref(), dev, "attn_kproj")?, &self.k_bias)?
            .reshape(vec![1, t, nkv, hd]).coerr()?.permute(vec![0, 2, 1, 3]).coerr()?.contiguous().coerr()?;
        let Some(v_proj) = self.v_proj.as_ref() else {
            return Err(ModelError::Forward(
                "device-путь не поддерживает слои с V=K (attention_k_eq_v)".into(),
            ));
        };
        let v = add_bias(proj_shared_hdmd(v_proj, h, &act, hdmd.as_ref(), dev, "attn_vproj")?, &self.v_bias)?
            .reshape(vec![1, t, nkv, hd]).coerr()?.permute(vec![0, 2, 1, 3]).coerr()?.contiguous().coerr()?;
        let q = apply_opt_head_norm(&q, self.q_norm.as_ref(), self.rms_eps)?;
        let k = apply_opt_head_norm(&k, self.k_norm.as_ref(), self.rms_eps)?;
        let q = q.rope_apply_dev(&state.rope_cos, &state.rope_sin, &state.pos_start, self.rotary_dim).coerr()?;
        let k = k.rope_apply_dev(&state.rope_cos, &state.rope_sin, &state.pos_start, self.rotary_dim).coerr()?;

        let attn = if kvl.k.dtype() == DType::U8 && kvl.k_scale.is_some() {
            let KvCacheLayer { k: kc, v: vc, k_scale: ksc, v_scale: vsc, .. } = kvl;
            let (Some(ksc), Some(vsc)) = (ksc.as_mut(), vsc.as_mut()) else {
                return Err(ModelError::Forward("NVFP4-KV без масштабов".into()));
            };
            kc.kv_append_quant_nvfp4_dev(ksc, &k, &state.pos_start).coerr()?;
            vc.kv_append_quant_nvfp4_dev(vsc, &v, &state.pos_start).coerr()?;
            q.flash_attention_nvfp4kv_dev(kc, vc, ksc, vsc, &state.tcache_dev, self.attn_scale, true)
                .map_err(|e| ModelError::Forward(e.to_string()))?
        } else if kvl.k.dtype() == DType::MXFP8 {
            // Квантованный KV (MTP-verify гибрида, чанк 2..8): квант-append
            // по device-позиции и flash-ядро MXFP8 с device-длиной — v2 для
            // Tq ≤ 8, скалярный split-K для длиннее.
            let KvCacheLayer { k: kc, v: vc, k_scale: ksc, v_scale: vsc, .. } = kvl;
            let (Some(ksc), Some(vsc)) = (ksc.as_mut(), vsc.as_mut()) else {
                return Err(ModelError::Forward("MXFP8-KV без масштабов".into()));
            };
            kc.kv_append_quant_mxfp8_dev(ksc, &k, &state.pos_start).coerr()?;
            vc.kv_append_quant_mxfp8_dev(vsc, &v, &state.pos_start).coerr()?;
            q.flash_attention_mxfp8kv_dev(kc, vc, ksc, vsc, &state.tcache_dev, self.attn_scale, true)
                .map_err(|e| ModelError::Forward(e.to_string()))?
        } else {
            kvl.k.kv_append_dev(&k, &state.pos_start).coerr()?;
            kvl.v.kv_append_dev(&v, &state.pos_start).coerr()?;
            // Prefill (Tq>1) → FA-4 device-resident-Tkv (Q-тайлы по BM=16, WMMA m16n8k16).
            // `flash_attention_dev` (= flash_decode_split) — decode-only: split по KV, без
            // Q-тайлинга → ~4× медленнее на Tq=256. Здесь нужен именно prefill-вариант.
            q.flash_attention_prefill_dev(&kvl.k, &kvl.v, &state.tcache_dev, self.attn_scale, true)
                .map_err(|e| ModelError::Forward(e.to_string()))?
        };
        let attn = attn.permute(vec![0, 2, 1, 3]).coerr()?.contiguous().coerr()?;
        let attn = match gate {
            Some(g) => attn.mul(&g.sigmoid().coerr()?).coerr()?,
            None => attn,
        };
        let attn = attn.reshape(vec![1, t, nh * hd]).coerr()?;
        self.o_proj.forward(&attn)
    }
}

impl LinearAttn {
    fn forward(&self, h: &Tensor, cache: &mut LayerCache, s: usize, device: Device, compute: DType) -> Result<Tensor, ModelError> {
        let (dk, dv, h_v, h_k, conv_dim, k) = (self.dk, self.dv, self.num_v_heads, self.num_k_heads, self.conv_dim, self.conv_k);

        // CUDA fast-path: device-резидентная цепочка (chunk_conv1d + silu +
        // prep_scatter + chunk_gated_delta_rule) одним Backend op'ом — без
        // host_vec'ов на qkv/a/b и без host scatter qe/ke/vv. Требует _dev
        // веса (build в non-CPU) и compute = F16/BF16/F32.
        if matches!(device, Device::Cuda(_))
            && self.conv_w_dev.is_some()
            && self.a_log_dev.is_some()
            && self.dt_bias_dev.is_some()
            && matches!(compute, DType::F16 | DType::BF16 | DType::F32)
        {
            if s <= SMALL_CHUNK_DEV && compute == DType::F16 && self.norm_w_f16.is_some() {
                return self.forward_small_batch_dev(h, cache, s);
            }
            let state = match cache {
                LayerCache::Linear(s) => s,
                LayerCache::Full(_) | LayerCache::Conv(_) => {
                    return Err(ModelError::Shape("linear layer got full cache".into()))
                }
            };
            return self.forward_cuda_chunk_prefill(h, state, s, dk, dv, h_v, h_k, conv_dim, k, device, compute);
        }
        let state = match cache {
            LayerCache::Linear(s) => s,
            LayerCache::Full(_) | LayerCache::Conv(_) => return Err(ModelError::Shape("linear layer got full cache".into())),
        };

        // CPU path (host-mix): полная host цепочка, как раньше.
        let dbg = dump_layers_on();
        let group = h_v / h_k;
        if dbg { record_layer_norm(1003, "h_in", h, s, 0); }
        let qkv = self.in_proj_qkv.forward(h)?;
        if dbg { record_layer_norm(1000, "qkv", &qkv, s, 0); }
        let qkv_v = host_vec(&qkv)?;
        let mut conv_out = causal_conv1d_stateful(&mut state.conv_state, &qkv_v, &self.conv_w, s, conv_dim, k);
        for x in conv_out.iter_mut() {
            *x /= 1.0 + (-*x).exp();
        }

        let a_v = host_vec(&self.in_proj_a.forward(h)?)?;
        let b_v = host_vec(&self.in_proj_b.forward(h)?)?;
        let (g, beta) = gated_delta_decay_beta(&a_v, &b_v, &self.a_log, &self.dt_bias, s, h_v);

        let mut qe = vec![0.0f32; h_v * s * dk];
        let mut ke = vec![0.0f32; h_v * s * dk];
        let mut vv = vec![0.0f32; h_v * s * dv];
        let v_off0 = self.key_dim * 2;
        for hi in 0..h_v {
            let kh = hi / group;
            for t in 0..s {
                let row = t * conv_dim;
                let qsrc = row + kh * dk;
                let ksrc = row + self.key_dim + kh * dk;
                let vsrc = row + v_off0 + hi * dv;
                let qdst = (hi * s + t) * dk;
                let vdst = (hi * s + t) * dv;
                qe[qdst..qdst + dk].copy_from_slice(&conv_out[qsrc..qsrc + dk]);
                ke[qdst..qdst + dk].copy_from_slice(&conv_out[ksrc..ksrc + dk]);
                vv[vdst..vdst + dv].copy_from_slice(&conv_out[vsrc..vsrc + dv]);
            }
        }
        let core = gated_delta_net_recurrent(
            &mut state.ssm_state, &qe, &ke, &vv, &g, &beta, h_v, s, dk, dv, self.q_scale,
        );
        let mut core_sh = vec![0.0f32; s * h_v * dv];
        for hi in 0..h_v {
            for t in 0..s {
                let src = (hi * s + t) * dv;
                let dst = (t * h_v + hi) * dv;
                core_sh[dst..dst + dv].copy_from_slice(&core[src..src + dv]);
            }
        }
        let core_t = Tensor::from_vec(core_sh, vec![1, s, h_v, dv], device).coerr()?.to_dtype(compute).coerr()?;
        if dbg { record_layer_norm(1002, "core", &core_t.reshape(vec![1, s, self.value_dim]).coerr()?, s, 0); }
        let z = self.in_proj_z.forward(h)?.reshape(vec![1, s, h_v, dv]).coerr()?;
        let normed = rms_norm(&core_t, &self.norm_weight, self.rms_eps).coerr()?;
        let normed = match z.silu_and_mul(&normed) {
            Ok(g) => g,
            Err(SynaptixError::Unsupported(_)) => normed.mul(&z.silu().coerr()?).coerr()?,
            Err(e) => return Err(ModelError::Forward(e.to_string())),
        };
        let normed = normed.reshape(vec![1, s, self.value_dim]).coerr()?;
        self.out_proj.forward(&normed)
    }

    /// Device-резидентный prefill через `Tensor::linear_attn_chunk_prefill`.
    /// Заменяет 4 host_vec'а (qkv/a/b/conv_state) + scatter-loop одним Backend
    /// op'ом. conv_state/ssm_state мигрируют host↔device временно. Bit-exact
    /// против host-mix пути для F32; для F16/BF16 compute — квант-tolerance.
    #[allow(clippy::too_many_arguments)]
    fn forward_cuda_chunk_prefill(
        &self,
        h: &Tensor,
        state: &mut GatedDeltaNetState,
        s: usize,
        dk: usize,
        dv: usize,
        h_v: usize,
        _h_k: usize,
        conv_dim: usize,
        k: usize,
        device: Device,
        compute: DType,
    ) -> Result<Tensor, ModelError> {
        const CS: usize = 64;
        let hdmd = hadamard_act_shared(h, &self.in_proj_qkv);
        let ptq_preq = if s > 8
            && self.in_proj_qkv.quant_dtype() == Some(DType::Ggml(synaptix_core::quant::GgmlType::Ptq1_0))
            && self.in_proj_z.quant_dtype() == Some(DType::Ggml(synaptix_core::quant::GgmlType::Ptq1_0))
            && !self.in_proj_qkv.has_lora()
            && !self.in_proj_z.has_lora()
        {
            hdmd.as_ref().and_then(|xh| xh.mxfp8_quantize_act().ok())
        } else {
            None
        };
        let qkv = if let Some((p, sc)) = &ptq_preq {
            prof(device, "la_inproj", || {
                let y = self.in_proj_qkv.forward_prequant(p, sc, s, h.dtype())?;
                y.reshape(vec![1, s, self.conv_dim]).coerr()
            })?
        } else {
            proj_shared_hdmd(&self.in_proj_qkv, h, &None, hdmd.as_ref(), device, "la_inproj")?
        };
        let a = prof(device, "la_in_a", || self.in_proj_a.forward(h))?;
        let b = prof(device, "la_in_b", || self.in_proj_b.forward(h))?;
        let conv_w = self.conv_w_dev.as_ref().ok_or_else(|| missing("conv_w_dev"))?;
        let dt_bias = self.dt_bias_dev.as_ref().ok_or_else(|| missing("dt_bias_dev"))?;
        let a_log = self.a_log_dev.as_ref().ok_or_else(|| missing("a_log_dev"))?;
        // prep_scatter ожидает a/b в F16 (как decode-путь); cast если compute другой.
        let (a_f16, b_f16) = prof(device, "la_cast", || -> Result<(Tensor, Tensor), ModelError> {
            Ok((
                if a.dtype() == DType::F16 { a.clone() } else { a.to_dtype(DType::F16).coerr()? },
                if b.dtype() == DType::F16 { b.clone() } else { b.to_dtype(DType::F16).coerr()? },
            ))
        })?;

        // Device-резидентный стейт: сеем из host один раз (когда зеркало None —
        // первый чанк / свежий KV), дальше переиспользуем между чанками без
        // host↔device round-trip'а (раньше каждый чанк делал from_vec read +
        // host_vec write = clone_dtoh sync на КАЖДЫЙ слой; это был host-stall).
        // host остаётся источником истины для decode-handoff — pipeline обновляет
        // его из dev ОДИН раз после всего prefill (sync_decode_host_state).
        prof(device, "la_state_in", || -> Result<(), ModelError> {
            if state.conv_state_dev.is_none() {
                let cs = Tensor::from_vec(state.conv_state.clone(), vec![k - 1, conv_dim], device)
                    .coerr()?
                    .to_dtype(compute)
                    .coerr()?;
                state.conv_state_dev = Some(cs);
            }
            if state.ssm_state_dev.is_none() {
                let ss = Tensor::from_vec(state.ssm_state.clone(), vec![h_v, dk, dv], device).coerr()?;
                state.ssm_state_dev = Some(ss);
            }
            Ok(())
        })?;

        // Backend op: chunk_conv1d + silu + prep_scatter + chunk_gated_delta_rule.
        // out = [h_v, s, dv] F32. Мутирует cs_t/ss_t (dev-зеркала) in-place.
        let conv_w_c;
        let conv_w = if conv_w.dtype() == compute {
            conv_w
        } else {
            conv_w_c = conv_w.to_dtype(compute).coerr()?;
            &conv_w_c
        };
        let out = {
            let cs_t = state.conv_state_dev.as_mut().ok_or_else(|| missing("conv_state_dev"))?;
            let ss_t = state.ssm_state_dev.as_mut().ok_or_else(|| missing("ssm_state_dev"))?;
            prof(device, "la_kernel", || qkv.linear_attn_chunk_prefill(
                conv_w, &a_f16, &b_f16, dt_bias, a_log,
                cs_t, ss_t,
                self.num_k_heads, h_v, dk, dv, k, CS, self.q_scale, true,
            ).coerr())?
        };

        prof(device, "la_post", || {
        // Layout перевод: [h_v, s, hv] → [1, s, h_v, hv] (старая цепочка ниже
        // ожидает (t·h_v+hi)·dv stride). transpose(0,1)+contiguous+reshape.
        let core_t = out
            .transpose(0, 1)
            .coerr()?
            .contiguous()
            .coerr()?
            .reshape(vec![1, s, h_v, dv])
            .coerr()?
            .to_dtype(compute)
            .coerr()?;
        let z = if let Some((p, sc)) = &ptq_preq {
            prof(device, "la_in_z", || {
                let y = self.in_proj_z.forward_prequant(p, sc, s, h.dtype())?;
                y.reshape(vec![1, s, h_v, dv]).coerr()
            })?
        } else {
            proj_shared_hdmd(&self.in_proj_z, h, &None, hdmd.as_ref(), device, "la_in_z")?
                .reshape(vec![1, s, h_v, dv]).coerr()?
        };
        let normed = rms_norm(&core_t, &self.norm_weight, self.rms_eps).coerr()?;
        let normed = match z.silu_and_mul(&normed) {
            Ok(g) => g,
            Err(SynaptixError::Unsupported(_)) => normed.mul(&z.silu().coerr()?).coerr()?,
            Err(e) => return Err(ModelError::Forward(e.to_string())),
        };
        let normed = normed.reshape(vec![1, s, self.value_dim]).coerr()?;
        self.out_proj.forward(&normed)
        })
    }

    /// Device-резидентный decode-шаг (T=1) для CUDA-graph: GEMM-проекции +
    /// fused linear-attn ядро (conv1d-update + prep + gated-delta-rule +
    /// RmsNormGated), всё на device без host round-trip. Требует засеянного
    /// `conv_state_dev`/`ssm_state_dev` (см. [`DecoderModel::sync_decode_dev_state`])
    /// и dev-весов (build при non-CPU). Compute-dtype должен быть F16.
    fn forward_decode_dev(&self, h: &Tensor, cache: &mut LayerCache) -> Result<Tensor, ModelError> {
        let state = match cache {
            LayerCache::Linear(s) => s,
            LayerCache::Full(_) | LayerCache::Conv(_) => return Err(ModelError::Shape("linear layer got full cache".into())),
        };
        let conv_w = self.conv_w_dev.as_ref().ok_or_else(|| missing("conv_w_dev"))?;
        let a_log = self.a_log_dev.as_ref().ok_or_else(|| missing("a_log_dev"))?;
        let dt_bias = self.dt_bias_dev.as_ref().ok_or_else(|| missing("dt_bias_dev"))?;
        let norm_w = self.norm_w_f16.as_ref().ok_or_else(|| missing("norm_w_f16"))?;
        // Свежий KV (короткий s<=SMALL_CHUNK_DEV префилл идёт этим же путём) —
        // зеркала ещё не созданы: засеять из host-векторов (нулевое состояние).
        // Существующие зеркала не трогаем: во время decode host отстаёт от dev.
        let dt = h.dtype();
        if state.conv_state_dev.is_none() || state.ssm_state_dev.is_none() {
            state
                .sync_to_device_dtype(h.device(), self.conv_dim, self.conv_k, self.num_v_heads, self.dk, self.dv, dt)
                .coerr()?;
        }
        let cs = state.conv_state_dev.as_mut().ok_or_else(|| missing("conv_state_dev (sync_to_device?)"))?;
        let ss = state.ssm_state_dev.as_mut().ok_or_else(|| missing("ssm_state_dev (sync_to_device?)"))?;

        let dev = h.device();
        let (qkv, a, b, z) = if self.fused_fmt() == Some(DType::MXFP8) && matches!(dt, DType::F16 | DType::BF16) {
            let hsz = h.dims()[h.rank() - 1];
            let h_row = h.reshape(vec![1usize, hsz]).coerr()?;
            let (xp, xs) = prof(dev, "lin_in_quant", || h_row.mxfp8_quantize_act()).coerr()?;
            let w_qkv = self.in_proj_qkv.quant_weight().ok_or_else(|| missing("in_proj_qkv"))?;
            let w_z = self.in_proj_z.quant_weight().ok_or_else(|| missing("in_proj_z"))?;
            let w_a = self.in_proj_a.quant_weight().ok_or_else(|| missing("in_proj_a"))?;
            let w_b = self.in_proj_b.quant_weight().ok_or_else(|| missing("in_proj_b"))?;
            let (p1, _) = prof(dev, "lin_in_qkv", || Tensor::dec_gemv_grouped(&[w_qkv, w_z, w_a], &xp, &xs, dt, None)).coerr()?;
            let (p2, _) = prof(dev, "lin_in_b", || Tensor::dec_gemv_grouped(&[w_b], &xp, &xs, dt, None)).coerr()?;
            let qkv = p1.narrow(1, 0, self.conv_dim).coerr()?;
            let z = p1.narrow(1, self.conv_dim, self.value_dim).coerr()?;
            let a = p1.narrow(1, self.conv_dim + self.value_dim, self.num_v_heads).coerr()?;
            (qkv, a, p2, z)
        } else {
            // in_qkv/a/b/z берут один `h` → квантуем 1×; qkv/z через prequant (NVFP4),
            // a/b — Dense [N=48] (forward сам, prequant их не касается).
            let act = quant_act_shared(h, self.in_proj_qkv.quant_dtype());
            let hdmd = hadamard_act_shared(h, &self.in_proj_qkv);
            let qkv = proj_shared_hdmd(&self.in_proj_qkv, h, &act, hdmd.as_ref(), dev, "lin_in_qkv")?;
            let a = prof(dev, "lin_in_a", || self.in_proj_a.forward(h))?;
            let b = prof(dev, "lin_in_b", || self.in_proj_b.forward(h))?;
            let z = proj_shared_hdmd(&self.in_proj_z, h, &act, hdmd.as_ref(), dev, "lin_in_z")?;
            (qkv, a, b, z)
        };
        let out = prof(dev, "lin_gdr_step", || qkv
            .linear_attn_decode_step(
                conv_w, &a, &b, dt_bias, a_log, &z, norm_w, cs, ss,
                self.num_k_heads, self.num_v_heads, self.dk, self.dv, self.conv_k,
                self.q_scale, self.rms_eps, false,
            ))
            .coerr()?;
        let out = out.reshape(vec![1, 1, self.value_dim]).coerr()?;
        prof(dev, "lin_oproj", || self.out_proj.forward(&out))
    }

    /// Device-резидентный prefill линейного слоя — **ждёт hybrid-сессии**. Для
    /// hybrid-моделей нужен chunked GatedDeltaNet device-резидентный путь
    /// (conv1d-update по chunk'у + chunk_gated_delta_rule с device-state). Сейчас
    /// `DecoderConfig::graph_prefill_ok` режет hybrid (`linear.is_none()`)
    /// заранее, так что в норме сюда не приходим; метод оставлен для полноты
    /// `Mixer`-енама и чтобы вызывающий `forward_prefill_dev` компилировался.
    fn forward_prefill_dev(&self, h: &Tensor, cache: &mut LayerCache) -> Result<Tensor, ModelError> {
        let device = h.device();
        let compute = h.dtype();
        if !matches!(device, Device::Cuda(_))
            || self.conv_w_dev.is_none()
            || self.a_log_dev.is_none()
            || self.dt_bias_dev.is_none()
            || !matches!(compute, DType::F16 | DType::BF16 | DType::F32)
        {
            return Err(ModelError::Forward(
                "forward_prefill_dev: linear mixer требует CUDA и device-зеркал весов".into(),
            ));
        }
        let s = h.dims()[1];
        if let Some(out) = self.try_small_chunk_dev(h, cache, s, compute)? {
            return Ok(out);
        }
        let state = match cache {
            LayerCache::Linear(s) => s,
            LayerCache::Full(_) | LayerCache::Conv(_) => return Err(ModelError::Shape("linear layer got full cache".into())),
        };
        self.forward_cuda_chunk_prefill(
            h, state, s, self.dk, self.dv, self.num_v_heads, self.num_k_heads, self.conv_dim,
            self.conv_k, device, compute,
        )
    }

    fn try_small_chunk_dev(
        &self,
        h: &Tensor,
        cache: &mut LayerCache,
        s: usize,
        compute: DType,
    ) -> Result<Option<Tensor>, ModelError> {
        if s == 0 || s > SMALL_CHUNK_DEV || compute != DType::F16 || self.norm_w_f16.is_none() {
            return Ok(None);
        }
        Ok(Some(self.forward_small_batch_dev(h, cache, s)?))
    }

    /// s <= SMALL_CHUNK_DEV токенов одним проходом: проекции (in_qkv/a/b/z) и
    /// out_proj — батчем M=s (веса читаются ОДИН раз, а не s раз, как в старом
    /// цикле полных decode-шагов), рекуррентное ядро (conv1d-update +
    /// gated-delta-rule + RmsNormGated) — последовательно по токенам: оно
    /// state-зависимо, но весов не читает. Для MTP verify (s=2) это убирает
    /// ~2× чтение весов linear-слоёв (~3 ГБ/шаг на 27B).
    /// SYN_LA_SMALLBATCH=0 возвращает старый цикл (A/B: нумерика M=2-GEMM
    /// слегка отличается от GEMV и меняет greedy-траекторию).
    fn forward_small_batch_dev(
        &self,
        h: &Tensor,
        cache: &mut LayerCache,
        s: usize,
    ) -> Result<Tensor, ModelError> {
        let state = match cache {
            LayerCache::Linear(st) => st,
            LayerCache::Full(_) | LayerCache::Conv(_) => return Err(ModelError::Shape("linear layer got full cache".into())),
        };
        let conv_w = self.conv_w_dev.as_ref().ok_or_else(|| missing("conv_w_dev"))?;
        let a_log = self.a_log_dev.as_ref().ok_or_else(|| missing("a_log_dev"))?;
        let dt_bias = self.dt_bias_dev.as_ref().ok_or_else(|| missing("dt_bias_dev"))?;
        let norm_w = self.norm_w_f16.as_ref().ok_or_else(|| missing("norm_w_f16"))?;
        if state.conv_state_dev.is_none() || state.ssm_state_dev.is_none() {
            state
                .sync_to_device(h.device(), self.conv_dim, self.conv_k, self.num_v_heads, self.dk, self.dv)
                .coerr()?;
        }
        let cs = state.conv_state_dev.as_mut().ok_or_else(|| missing("conv_state_dev (sync_to_device?)"))?;
        let ss = state.ssm_state_dev.as_mut().ok_or_else(|| missing("ssm_state_dev (sync_to_device?)"))?;

        let dev = h.device();
        let act = quant_act_shared(h, self.in_proj_qkv.quant_dtype());
        let hdmd = hadamard_act_shared(h, &self.in_proj_qkv);
        let qkv = proj_shared_hdmd(&self.in_proj_qkv, h, &act, hdmd.as_ref(), dev, "lin_in_qkv")?;
        let a = prof(dev, "lin_in_a", || self.in_proj_a.forward(h))?;
        let b = prof(dev, "lin_in_b", || self.in_proj_b.forward(h))?;
        let z = proj_shared_hdmd(&self.in_proj_z, h, &act, hdmd.as_ref(), dev, "lin_in_z")?;

        let mut parts = Vec::with_capacity(s);
        for t in 0..s {
            let sl = |x: &Tensor| -> Result<Tensor, ModelError> {
                x.narrow(1, t, 1).coerr()?.contiguous().coerr()
            };
            let (qkv_t, a_t, b_t, z_t) = (sl(&qkv)?, sl(&a)?, sl(&b)?, sl(&z)?);
            let out_t = prof(dev, "lin_gdr_step", || qkv_t
                .linear_attn_decode_step(
                    conv_w, &a_t, &b_t, dt_bias, a_log, &z_t, norm_w, cs, ss,
                    self.num_k_heads, self.num_v_heads, self.dk, self.dv, self.conv_k,
                    self.q_scale, self.rms_eps, false,
                ))
                .coerr()?;
            parts.push(out_t.reshape(vec![1usize, 1, self.value_dim]).coerr()?);
        }
        let normed = if s == 1 {
            parts.pop().expect("s >= 1")
        } else {
            let refs: Vec<&Tensor> = parts.iter().collect();
            Tensor::cat(&refs, 1).coerr()?
        };
        prof(dev, "lin_oproj", || self.out_proj.forward(&normed))
    }
}

const SMALL_CHUNK_DEV: usize = 8;

#[derive(Clone, Copy)]
enum FusedIn<'a> {
    Pair(&'a (Tensor, Tensor)),
    Dense(&'a Tensor),
}

fn missing(what: &str) -> ModelError {
    ModelError::Forward(format!("forward_decode_dev: {what} не инициализирован"))
}

/// Fused `hidden = x + residual; normed = RMSNorm(hidden) * weight` (один launch
/// вместо add + rms_norm). `weight` уже с пред-baked гейном (+1 для OnePlus при
/// load) → Plain-вариант. Fallback на decomposed при Unsupported (CPU/нет ядра).
fn fused_add_norm(
    dev: Device,
    x: &Tensor,
    residual: &Tensor,
    weight: &Tensor,
    eps: f32,
) -> Result<(Tensor, Tensor), ModelError> {
    prof(dev, "rms_norm_residual", || {
        match x.rms_norm_residual_fused(residual, weight, eps, false) {
            Ok(pair) => Ok(pair),
            Err(SynaptixError::Unsupported(_)) | Err(SynaptixError::NonContiguous) => {
                let hidden = residual.add(x)?;
                let normed = rms_norm(&hidden, weight, eps)?;
                Ok((hidden, normed))
            }
            Err(e) => Err(e),
        }
    })
    .coerr()
}

/// rms_norm + (опц.) prequant ОДНИМ ядром (эпилог нормы; бит-в-бит с
/// rms_norm_fused→quantize_act, гейт cuda_rms_mod_quant::rms_w). `want` =
/// формат веса потребителей (NVFP4|MXFP8).
#[allow(clippy::type_complexity)]
fn rms_norm_quant(
    x: &Tensor,
    w: &Tensor,
    eps: f32,
    want: Option<DType>,
) -> Result<(Tensor, Option<(Tensor, Tensor, DType)>), ModelError> {
    if matches!(x.device(), Device::Cuda(_))
        && matches!(x.dtype(), DType::F16 | DType::BF16)
    {
        let fused = match want {
            Some(DType::NVFP4) => x.rms_quant_nvfp4(w, eps, false).ok(),
            Some(DType::MXFP8) => x.rms_quant_mxfp8(w, eps, false).ok(),
            _ => None,
        };
        if let Some((y, p, sc)) = fused {
            return Ok((y, Some((p, sc, want.unwrap()))));
        }
    }
    Ok((rms_norm(x, w, eps).coerr()?, None))
}

/// Квантует `h` ОДИН раз в формате веса `fmt` для шаринга между проекциями из
/// него (q/k/v; in_qkv/z; gate/up). None если backend не умеет (CPU) или
/// формат не подходит → проекции квантуют сами.
fn quant_act_shared(h: &Tensor, fmt: Option<DType>) -> Option<(Tensor, Tensor, DType)> {
    match fmt {
        Some(DType::NVFP4) => h.nvfp4_quantize_act().ok().map(|(p, s)| (p, s, DType::NVFP4)),
        // MXFP8 — только декод: одна строка квантуется natural-раскладкой и
        // уходит в GEMV; на префилле пара такого вида GEMM'у не годится.
        Some(DType::MXFP8) if h.dims()[..h.rank() - 1].iter().product::<usize>() == 1 => {
            h.mxfp8_quantize_act().ok().map(|(p, s)| (p, s, DType::MXFP8))
        }
        _ => None,
    }
}

/// Поворачивает `h` преобразованием Адамара ОДИН раз для проекций с общим входом
/// (`q/k/v`, `in_qkv/z`, `gate/up` у PrismML Bonsai).
fn hadamard_act_shared(h: &Tensor, ql: &QLinear) -> Option<Tensor> {
    let (bs, signs) = ql.hadamard_spec()?;
    h.hadamard_block(signs, bs, false).ok()
}

fn proj_shared_hdmd(
    ql: &QLinear,
    h: &Tensor,
    act: &Option<(Tensor, Tensor, DType)>,
    hdmd: Option<&Tensor>,
    dev: Device,
    name: &'static str,
) -> Result<Tensor, ModelError> {
    if let Some(xh) = hdmd {
        if ql.hadamard_spec().is_some() {
            return prof(dev, name, || ql.forward_pre_hadamard(xh, h));
        }
    }
    proj_shared(ql, h, act, dev, name)
}

/// Проекция из `h` через общую квант-активацию `act` (без повторного quantize),
/// если формат веса совпадает с форматом пары; иначе обычный `forward`. Форма
/// выхода = как у `forward`: ведущие dims `h` + `[N]`. Обёрнута в `prof`.
fn proj_shared(
    ql: &QLinear,
    h: &Tensor,
    act: &Option<(Tensor, Tensor, DType)>,
    dev: Device,
    name: &'static str,
) -> Result<Tensor, ModelError> {
    prof(dev, name, || {
        if let Some((p, s, fmt)) = act {
            let skip = ql.quant_weight().is_some_and(|w| w.is_a16() || (w.dtype() == DType::NVFP4 && w.has_global()));
            if !skip && ql.quant_dtype() == Some(*fmt) && !ql.has_lora() {
                let lead = &h.dims()[..h.rank() - 1];
                let m: usize = lead.iter().product();
                let out = ql.forward_prequant(p, s, m, h.dtype())?; // [m, N]
                let mut shape = lead.to_vec();
                shape.push(out.dims()[out.rank() - 1]);
                return out.reshape(shape).map_err(|e| ModelError::Forward(e.to_string()));
            }
        }
        ql.forward(h)
    })
}

fn apply_opt_norm(x: &Tensor, w: Option<&Tensor>, eps: f32) -> Result<Tensor, ModelError> {
    match w {
        Some(w) => rms_norm(x, w, eps).coerr(),
        None => Ok(x.clone()),
    }
}

/// `t + bias` по последней оси (смещения q/k/v-проекций); без bias — как есть.
fn add_bias(t: Tensor, bias: &Option<Tensor>) -> Result<Tensor, ModelError> {
    match bias {
        Some(b) => t.broadcast_add(b).map_err(|e| ModelError::Forward(format!("attn bias: {e}"))),
        None => Ok(t),
    }
}

fn apply_opt_head_norm(x: &Tensor, w: Option<&Tensor>, eps: f32) -> Result<Tensor, ModelError> {
    match w {
        Some(w) => rms_norm(x, w, eps).coerr(),
        None => Ok(x.clone()),
    }
}

fn host_vec(t: &Tensor) -> Result<Vec<f32>, ModelError> {
    t.to_dtype(DType::F32)
        .and_then(|x| x.flatten_all())
        .and_then(|x| x.to_vec1::<f32>())
        .map_err(|e| ModelError::Forward(e.to_string()))
}

thread_local! {
    static LAYER_DUMP: std::cell::RefCell<Vec<(usize, String, Vec<f32>)>> = const { std::cell::RefCell::new(Vec::new()) };
}

static DUMP_LAYERS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static DUMP_GTOK: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(usize::MAX);

/// Включить/выключить per-слойный дамп скрытых состояний (диагностика
/// chunked-prefill бага, см. [`record_layer_norm`]). Дефолт ВЫКЛ.
pub fn set_dump_layers(on: bool) {
    DUMP_LAYERS.store(on, std::sync::atomic::Ordering::Relaxed);
}

fn dump_layers_on() -> bool {
    DUMP_LAYERS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Глобальный токен, чьё состояние пишется в дамп. `None` (default) — последний
/// токен текущего чанка. См. [`record_layer_norm`].
pub fn set_dump_gtok(gtok: Option<usize>) {
    DUMP_GTOK.store(gtok.unwrap_or(usize::MAX), std::sync::atomic::Ordering::Relaxed);
}

fn dump_gtok() -> Option<usize> {
    match DUMP_GTOK.load(std::sync::atomic::Ordering::Relaxed) {
        usize::MAX => None,
        g => Some(g),
    }
}

/// Записать L2-норму + первый элемент скрытого состояния токена после под-слоя
/// `tag` слоя `idx`. По умолчанию — последний токен (позиция past+s-1); если
/// задан [`set_dump_gtok`] — глобальный токен этой позиции (локальный idx =
/// gtok-past), если он попадает в текущий чанк [past, past+s). Диагностика
/// chunked-prefill.
fn record_layer_norm(idx: usize, tag: &str, hidden: &Tensor, s: usize, past: usize) {
    let local = match dump_gtok() {
        Some(g) => {
            if g < past || g >= past + s { return; }
            g - past
        }
        None => s - 1,
    };
    let last = match hidden.narrow(1, local, 1).and_then(|t| t.to_dtype(DType::F32)).and_then(|t| t.flatten_all()).and_then(|t| t.to_vec1::<f32>()) {
        Ok(v) => v,
        Err(_) => return,
    };
    LAYER_DUMP.with(|d| d.borrow_mut().push((idx, tag.to_string(), last)));
}

/// Забрать и очистить накопленный per-layer дамп полных векторов. См. [`record_layer_norm`].
pub fn layer_dump_take() -> Vec<(usize, String, Vec<f32>)> {
    LAYER_DUMP.with(|d| std::mem::take(&mut *d.borrow_mut()))
}

pub fn partial_rope(
    x: &Tensor,
    rope: &RopeCache,
    start: usize,
    len: usize,
    rotary_dim: usize,
    head_dim: usize,
    pos: RopePositions,
) -> CoreResult<Tensor> {
    if rotary_dim == 0 {
        return Ok(x.clone());
    }
    let rotate = |x_rot: &Tensor| -> CoreResult<Tensor> {
        match pos {
            RopePositions::Sequential => apply_rope_range(x_rot, rope, start, len, RopeLayout::Split),
            RopePositions::Shifted(delta) => {
                let shifted = start as i64 + delta;
                if shifted < 0 {
                    return Err(synaptix_core::error::SynaptixError::Other(format!(
                        "rope: позиция {start} со сдвигом {delta} отрицательна"
                    )));
                }
                apply_rope_range(x_rot, rope, shifted as usize, len, RopeLayout::Split)
            }
            RopePositions::Tables { cos, sin } => {
                let cos = cos.narrow(0, start, len)?.contiguous()?;
                let sin = sin.narrow(0, start, len)?.contiguous()?;
                apply_rope_with_cossin(x_rot, &cos, &sin, RopeLayout::Split)
            }
        }
    };
    if rotary_dim == head_dim {
        return rotate(x);
    }
    let dev = x.device();
    let x_rot = prof(dev, "rope_split_in", || x.narrow(3, 0, rotary_dim)?.contiguous())?;
    let x_pass = x.narrow(3, rotary_dim, head_dim - rotary_dim)?.contiguous()?;
    let rotated = prof(dev, "rope_kernel", || rotate(&x_rot))?;
    prof(dev, "rope_cat", || Tensor::cat(&[&rotated, &x_pass], 3))
}

fn repeat_kv(x: &Tensor, group_size: usize) -> CoreResult<Tensor> {
    if group_size == 1 {
        return Ok(x.clone());
    }
    let dims = x.dims();
    let (b, n_kv, s, d) = (dims[0], dims[1], dims[2], dims[3]);
    let x_un = x.unsqueeze(2)?;
    let reps = Tensor::zeros(vec![b, n_kv, group_size, s, d], x.dtype(), x.device())?;
    let x_b = x_un.broadcast_add(&reps)?;
    x_b.reshape(vec![b, n_kv * group_size, s, d])
}

#[allow(clippy::too_many_arguments)]
fn build_mask(
    s_new: usize,
    s_total: usize,
    past: usize,
    window: Option<usize>,
    device: Device,
    dtype: DType,
    bidi_spans: &[(usize, usize)],
    q_abs_base: usize,
    k_abs_base: usize,
) -> CoreResult<Tensor> {
    // Внутри своего участка токен смотрит вперёд: у Gemma-4 так устроены блоки
    // картинки. Участок ищем по АБСОЛЮТНОЙ позиции — локальные индексы маски
    // сдвинуты и ring-стартом sliding-слоя, и началом чанка префилла.
    let span_of = |abs: usize| -> Option<usize> {
        bidi_spans.iter().position(|(a, b)| abs >= *a && abs < *b)
    };
    let mut data = vec![0.0_f32; s_new * s_total];
    for i in 0..s_new {
        let qi = past + i;
        let q_span = if bidi_spans.is_empty() { None } else { span_of(q_abs_base + i) };
        for j in 0..s_total {
            let same_span = match q_span {
                Some(sp) => span_of(k_abs_base + j) == Some(sp),
                None => false,
            };
            let causal_ok = j <= qi || same_span;
            let window_ok = match window {
                Some(w) => qi < j + w || same_span,
                None => true,
            };
            if !(causal_ok && window_ok) {
                data[i * s_total + j] = MASK_NEG;
            }
        }
    }
    let m = Tensor::from_vec(data, vec![s_new, s_total], device)?;
    if dtype != DType::F32 {
        m.to_dtype(dtype)
    } else {
        Ok(m)
    }
}

trait CoreResultExt<T> {
    fn coerr(self) -> Result<T, ModelError>;
}
impl<T> CoreResultExt<T> for CoreResult<T> {
    fn coerr(self) -> Result<T, ModelError> {
        self.map_err(|e: SynaptixError| ModelError::Forward(e.to_string()))
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    #[error("model load: {0}")]
    Load(String),
    #[error("model build: {0}")]
    Build(String),
    #[error("model shape: {0}")]
    Shape(String),
    #[error("model forward: {0}")]
    Forward(String),
}

/// Флаги трассировки читаются из окружения один раз: `env::var` берёт
/// глобальную блокировку и аллоцирует, а эти проверки стоят в горячем пути
/// префилла и декода.
fn env_flag(cell: &'static std::sync::OnceLock<bool>, name: &str) -> bool {
    *cell.get_or_init(|| std::env::var_os(name).is_some())
}

fn trace_prefill_mem() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    env_flag(&F, "SYN_TRACE_PREFILL_MEM")
}

fn trace_decode() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    env_flag(&F, "SYN_TRACE_DECODE")
}

fn trace_graph() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    env_flag(&F, "SYN_TRACE_GRAPH")
}

pub mod lora;
pub mod train_access;


/// Чтение/запись элементов F32/F16/BF16 из сырых байт.
fn host_read(dt: DType, b: &[u8], i: usize) -> f32 {
    match dt {
        DType::BF16 => f32::from_bits((u16::from_le_bytes([b[2 * i], b[2 * i + 1]]) as u32) << 16),
        DType::F16 => half::f16::from_le_bytes([b[2 * i], b[2 * i + 1]]).to_f32(),
        _ => f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]),
    }
}

fn host_write(dt: DType, b: &mut [u8], i: usize, v: f32) {
    match dt {
        DType::BF16 => b[2 * i..2 * i + 2].copy_from_slice(&half::bf16::from_f32(v).to_le_bytes()),
        DType::F16 => b[2 * i..2 * i + 2].copy_from_slice(&half::f16::from_f32(v).to_le_bytes()),
        _ => b[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes()),
    }
}

impl ShortConv {
    /// Слитая свёртка на CPU: `y = C ⊙ conv(B ⊙ x)` и сдвиг состояния за один проход,
    /// параллельно по строкам времени. `None` — не CPU/не тот тип (общий путь тензорами).
    fn forward_host(&self, bcx: &Tensor, st: &mut ConvState) -> Result<Option<Tensor>, ModelError> {
        use rayon::prelude::*;
        let dt = bcx.dtype();
        if !bcx.device().is_cpu() || !matches!(dt, DType::F32 | DType::F16 | DType::BF16) || !st.state.device().is_cpu() {
            return Ok(None);
        }
        let bcx = bcx.contiguous().coerr()?;
        let (bsz, s, hid, k) = (bcx.dims()[0], bcx.dims()[1], self.hidden, self.k);
        let Some(src) = bcx.storage().as_cpu() else { return Ok(None) };
        let es = dt.bytes_for_numel(1);
        let off = bcx.layout().offset() * es;
        let src = &src.as_bytes()[off..off + bsz * s * 3 * hid * es];
        let prev: Vec<f32> = st.state.to_dtype(DType::F32).coerr()?.flatten_all().coerr()?.to_vec1::<f32>().coerr()?; // [B, k−1, H]
        let taps = &self.taps_host;
        let mut out = vec![0u8; bsz * s * hid * es];
        let mut new_state = vec![0f32; bsz * (k - 1) * hid];
        const RT: usize = 16;
        for bi in 0..bsz {
            let src_b = &src[bi * s * 3 * hid * es..(bi + 1) * s * 3 * hid * es];
            let prev_b = &prev[bi * (k - 1) * hid..(bi + 1) * (k - 1) * hid];
            // B⊙x строки t (t < 0 — из состояния)
            let bx = |t: isize, c: usize| -> f32 {
                if t < 0 {
                    prev_b[((k - 1) as isize + t) as usize * hid + c]
                } else {
                    let r = t as usize * 3 * hid;
                    host_read(dt, src_b, r + c) * host_read(dt, src_b, r + 2 * hid + c)
                }
            };
            let out_b = &mut out[bi * s * hid * es..(bi + 1) * s * hid * es];
            out_b.par_chunks_mut(RT * hid * es).enumerate().for_each(|(ci, oc)| {
                let t0 = ci * RT;
                let rows = oc.len() / (hid * es);
                // окно B⊙x для строк [t0 − (k−1), t0 + rows)
                let wl = rows + k - 1;
                let mut win = vec![0f32; wl * hid];
                for wr in 0..wl {
                    let t = t0 as isize - (k - 1) as isize + wr as isize;
                    for c in 0..hid {
                        win[wr * hid + c] = bx(t, c);
                    }
                }
                let mut acc = vec![0f32; hid];
                for r in 0..rows {
                    acc.iter_mut().for_each(|a| *a = 0.0);
                    for j in 0..k {
                        let wrow = &win[(r + j) * hid..(r + j + 1) * hid];
                        let trow = &taps[j * hid..(j + 1) * hid];
                        for ((a, &v), &w) in acc.iter_mut().zip(wrow).zip(trow) {
                            *a += v * w;
                        }
                    }
                    let cr = (t0 + r) * 3 * hid + hid;
                    for (c, &a) in acc.iter().enumerate() {
                        host_write(dt, oc, r * hid + c, host_read(dt, src_b, cr + c) * a);
                    }
                }
            });
            let ns = &mut new_state[bi * (k - 1) * hid..(bi + 1) * (k - 1) * hid];
            for r in 0..k - 1 {
                let t = s as isize - (k - 1) as isize + r as isize;
                for c in 0..hid {
                    ns[r * hid + c] = bx(t, c);
                }
            }
        }
        st.state = Tensor::from_vec(new_state, vec![bsz, k - 1, hid], Device::Cpu).coerr()?;
        Ok(Some(Tensor::from_raw_bytes(out, vec![bsz, s, hid], dt, Device::Cpu).coerr()?))
    }

    fn bytes(&self) -> usize {
        self.in_proj.bytes() + self.out_proj.bytes() + self.taps.iter().map(|t| tensor_bytes(Some(t))).sum::<usize>()
    }

    fn to_device(&self, dev: Device) -> Result<Self, ModelError> {
        Ok(Self {
            in_proj: self.in_proj.to_device(dev)?,
            out_proj: self.out_proj.to_device(dev)?,
            taps: self.taps.iter().map(|t| t.to_device(dev).coerr()).collect::<Result<_, _>>()?,
            taps_all: self.taps_all.to_device(dev).coerr()?,
            taps_host: self.taps_host.clone(),
            k: self.k,
            hidden: self.hidden,
        })
    }

    /// `h` `[B, S, H]` → `[B, S, H]`; состояние сдвигается на S шагов.
    fn forward(&self, h: &Tensor, cache: &mut LayerCache) -> Result<Tensor, ModelError> {
        let LayerCache::Conv(st) = cache else {
            return Err(ModelError::Shape("short-conv слой получил не свой кэш".into()));
        };
        let (b, s, hid) = (h.dims()[0], h.dims()[1], self.hidden);
        let bcx = self.in_proj.forward(h)?; // [B, S, 3H]
        if let Some(y) = self.forward_host(&bcx, st)? {
            return self.out_proj.forward(&y);
        }
        let part = |i: usize| -> Result<Tensor, ModelError> { bcx.narrow(2, i * hid, hid).coerr()?.contiguous().coerr() };
        let (bg, cg, x) = (part(0)?, part(1)?, part(2)?);
        let bx = bg.mul(&x).coerr()?;
        // окно: [прошлые k−1 | новые S]
        let win = Tensor::cat(&[&st.state.to_dtype(bx.dtype()).coerr()?, &bx], 1).coerr()?; // [B, k−1+S, H]
        if s == 1 {
            // декод: окно [B, k, H] · отводы [1, k, H] → сумма по k
            let y = win.broadcast_mul(&self.taps_all).coerr()?.sum_keepdim(1).coerr()?;
            st.state = win.narrow(1, 1, self.k - 1).coerr()?.contiguous().coerr()?;
            let out = cg.mul(&y).coerr()?;
            return self.out_proj.forward(&out);
        }
        let mut y: Option<Tensor> = None;
        for (j, w) in self.taps.iter().enumerate() {
            let term = win.narrow(1, j, s).coerr()?.broadcast_mul(w).coerr()?;
            y = Some(match y {
                Some(a) => a.add(&term).coerr()?,
                None => term,
            });
        }
        let y = y.ok_or_else(|| ModelError::Shape("свёртка без отводов".into()))?;
        st.state = win.narrow(1, s, self.k - 1).coerr()?.contiguous().coerr()?;
        let _ = b;
        let out = cg.mul(&y).coerr()?;
        self.out_proj.forward(&out)
    }
}
