use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;
use synaptix_llm_common::{ModelError, QLinear, WeightSource};
use synaptix_ops::attention::linear::{
    gated_delta_decay_beta, gated_delta_net_recurrent, GatedDeltaNetState,
};
use synaptix_ops::conv::causal_conv1d::causal_conv1d_stateful;
use synaptix_ops::norm::rms_norm::rms_norm;

use crate::config::Qwen4ExpConfig;
use crate::norm::{coerr, stage};

const CHUNK: usize = 64;

/// Длина скана для чанка `s`. Ядро дополняет длину до кратной чанку, поэтому
/// на декоде (`s = 1`) чанк в 64 шага означал бы 64 шага скана вместо одного.
/// Крупнее 64 брать нельзя: ядра чанк-скана рассчитаны на этот размер, и всё
/// остальное тихо уходит на host-путь.
fn scan_chunk(s: usize) -> usize {
    if s < CHUNK {
        s.max(1)
    } else {
        CHUNK
    }
}

/// Снимок рекуррентного состояния слоя. Копия живёт там же, где истина:
/// на карте — device-копией (её снятие и возврат стоят одну memcpy внутри
/// VRAM), на хосте — векторами.
pub struct GdnSnap {
    conv_dev: Option<Tensor>,
    ssm_dev: Option<Tensor>,
    conv_host: Vec<f32>,
    ssm_host: Vec<f32>,
}

impl GdnSnap {
    pub fn take(state: &GatedDeltaNetState) -> Result<Self, ModelError> {
        // Состояние на карте — истина там, хостовая копия устарела: не
        // копируем её (3 МБ на слой, ~110 МБ memcpy на спекулятивный шаг).
        let host = |dev: &Option<Tensor>, v: &Vec<f32>| if dev.is_some() { Vec::new() } else { v.clone() };
        Ok(Self {
            conv_dev: clone_dev(state.conv_state_dev.as_ref())?,
            ssm_dev: clone_dev(state.ssm_state_dev.as_ref())?,
            conv_host: host(&state.conv_state_dev, &state.conv_state),
            ssm_host: host(&state.ssm_state_dev, &state.ssm_state),
        })
    }

    /// Снимок в постоянные буферы `bufs` (conv, ssm): копии по фиксированным
    /// адресам вместо свежих тензоров — ложится в CUDA-граф шага декода.
    pub fn take_into(state: &GatedDeltaNetState, bufs: &(Tensor, Tensor)) -> Result<Self, ModelError> {
        let (Some(c), Some(s)) = (state.conv_state_dev.as_ref(), state.ssm_state_dev.as_ref()) else {
            return Self::take(state);
        };
        crate::seg_graph::copy_into_fixed(&bufs.0, c)?;
        crate::seg_graph::copy_into_fixed(&bufs.1, s)?;
        Ok(Self::from_bufs(bufs))
    }

    /// Снимок, уже лежащий в постоянных буферах (их заполнил граф).
    pub fn from_bufs(bufs: &(Tensor, Tensor)) -> Self {
        Self { conv_dev: Some(bufs.0.clone()), ssm_dev: Some(bufs.1.clone()), conv_host: Vec::new(), ssm_host: Vec::new() }
    }

    pub fn restore(&self, state: &mut GatedDeltaNetState) -> Result<(), ModelError> {
        if self.conv_dev.is_none() {
            state.conv_state.clone_from(&self.conv_host);
        }
        if self.ssm_dev.is_none() {
            state.ssm_state.clone_from(&self.ssm_host);
        }
        put_dev(&mut state.conv_state_dev, self.conv_dev.as_ref())?;
        put_dev(&mut state.ssm_state_dev, self.ssm_dev.as_ref())?;
        Ok(())
    }

    /// Отпустить device-половину снимка: истина продублирована в
    /// host-векторах, и `restore` соберёт зеркала из них заново. Возвращает
    /// освобождённые байты. См. `ModelCache::park_to_host`.
    pub fn park_to_host(&mut self) -> usize {
        let bytes = dev_bytes(self.conv_dev.as_ref()) + dev_bytes(self.ssm_dev.as_ref());
        // `take` не копирует устаревший хост при живом device-состоянии —
        // перед сбросом device-половины истину надо скачать.
        let down = |t: &Option<Tensor>, v: &mut Vec<f32>| {
            if let (Some(t), true) = (t, v.is_empty()) {
                if let Ok(h) = t.to_dtype(DType::F32).and_then(|x| x.to_device(Device::Cpu)).and_then(|x| x.flatten_all()).and_then(|x| x.to_vec1::<f32>()) {
                    *v = h;
                }
            }
        };
        down(&self.conv_dev, &mut self.conv_host);
        down(&self.ssm_dev, &mut self.ssm_host);
        self.conv_dev = None;
        self.ssm_dev = None;
        bytes
    }

    pub fn device_bytes(&self) -> usize {
        dev_bytes(self.conv_dev.as_ref()) + dev_bytes(self.ssm_dev.as_ref())
    }

    /// Состояние снимка на хосте (свёртка, рекуррентная матрица) — для
    /// выгрузки головы сессии; истина с карты, если она там.
    pub fn host_vecs(&self) -> Result<(Vec<f32>, Vec<f32>), ModelError> {
        let get = |t: &Option<Tensor>, v: &Vec<f32>| -> Result<Vec<f32>, ModelError> {
            match t {
                Some(t) => coerr(t.to_dtype(DType::F32).and_then(|x| x.to_device(Device::Cpu)).and_then(|x| x.flatten_all()).and_then(|x| x.to_vec1::<f32>())),
                None => Ok(v.clone()),
            }
        };
        Ok((get(&self.conv_dev, &self.conv_host)?, get(&self.ssm_dev, &self.ssm_host)?))
    }

    /// Снимок из хостовых векторов (загрузка головы сессии): `restore`
    /// положит их в состояние слоя, зеркала на карте пересеются сами.
    pub fn from_host(conv: Vec<f32>, ssm: Vec<f32>) -> Self {
        Self { conv_dev: None, ssm_dev: None, conv_host: conv, ssm_host: ssm }
    }
}

fn dev_bytes(t: Option<&Tensor>) -> usize {
    t.map(|t| t.dtype().bytes_for_numel(t.numel())).unwrap_or(0)
}

fn clone_dev(src: Option<&Tensor>) -> Result<Option<Tensor>, ModelError> {
    let Some(src) = src else { return Ok(None) };
    let mut dst = coerr(Tensor::zeros(src.dims().to_vec(), src.dtype(), src.device()))?;
    coerr(dst.copy_from(src))?;
    Ok(Some(dst))
}

fn put_dev(slot: &mut Option<Tensor>, src: Option<&Tensor>) -> Result<(), ModelError> {
    match (slot.as_mut(), src) {
        (Some(dst), Some(src)) => coerr(dst.copy_from(src)),
        (_, None) => {
            *slot = None;
            Ok(())
        }
        (None, Some(src)) => {
            *slot = clone_dev(Some(src))?;
            Ok(())
        }
    }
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
    conv_w_dev: Option<Tensor>,
    a_log_dev: Option<Tensor>,
    dt_bias_dev: Option<Tensor>,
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
    gate_sigmoid: bool,
    device: Device,
    compute: DType,
}

impl LinearAttn {
    pub fn load(
        weights: &dyn WeightSource,
        prefix: &str,
        cfg: &Qwen4ExpConfig,
        device: Device,
        compute: DType,
        quant: DType,
    ) -> Result<Self, ModelError> {
        let lc = &cfg.linear;
        let lin = |name: &str| -> Result<QLinear, ModelError> {
            let key = format!("{prefix}.{name}.weight");
            if let Some(prequant) = weights.quant(&key, device) {
                return Ok(QLinear::Quant(prequant?));
            }
            let w = weights.tensor(&key, device, if quant.is_quantized() { DType::F16 } else { compute })?;
            QLinear::build(w, quant, compute)
        };
        let host_f32 = |name: &str| -> Result<Vec<f32>, ModelError> {
            weights
                .tensor(&format!("{prefix}.{name}"), Device::Cpu, DType::F32)?
                .flatten_all()
                .and_then(|x| x.to_vec1::<f32>())
                .map_err(|e| ModelError::Load(e.to_string()))
        };

        let conv_w = host_f32("conv1d.weight")?;
        let a_log = host_f32("A_log")?;
        let dt_bias = host_f32("dt_bias")?;
        let norm_weight = weights.tensor(&format!("{prefix}.norm.weight"), device, compute)?;
        let (conv_dim, ck, nv) = (lc.conv_dim(), lc.conv_kernel, lc.num_value_heads);
        let (conv_w_dev, a_log_dev, dt_bias_dev) = if device.is_cpu() {
            (None, None, None)
        } else {
            (
                Some(coerr(coerr(Tensor::from_vec(conv_w.clone(), vec![conv_dim, ck], device))?
                    .to_dtype(compute))?),
                Some(coerr(Tensor::from_vec(a_log.clone(), vec![nv], device))?),
                Some(coerr(Tensor::from_vec(dt_bias.clone(), vec![nv], device))?),
            )
        };

        Ok(Self {
            in_proj_qkv: lin("in_proj_qkv")?,
            in_proj_a: lin("in_proj_a")?,
            in_proj_b: lin("in_proj_b")?,
            in_proj_z: lin("in_proj_z")?,
            out_proj: lin("out_proj")?,
            conv_w,
            a_log,
            dt_bias,
            norm_weight,
            conv_w_dev,
            a_log_dev,
            dt_bias_dev,
            num_k_heads: lc.num_key_heads,
            num_v_heads: lc.num_value_heads,
            dk: lc.key_head_dim,
            dv: lc.value_head_dim,
            conv_k: lc.conv_kernel,
            key_dim: lc.key_dim(),
            value_dim: lc.value_dim(),
            conv_dim: lc.conv_dim(),
            q_scale: 1.0 / (lc.key_head_dim as f32).sqrt(),
            rms_eps: cfg.rms_norm_eps,
            gate_sigmoid: cfg.output_gate_sigmoid,
            device,
            compute,
        })
    }

    pub fn make_state(&self) -> GatedDeltaNetState {
        GatedDeltaNetState {
            conv_state: vec![0.0; (self.conv_k - 1) * self.conv_dim],
            ssm_state: vec![0.0; self.num_v_heads * self.dk * self.dv],
            conv_state_dev: None,
            ssm_state_dev: None,
        }
    }

    fn gate(&self, core: &Tensor, z: &Tensor) -> Result<Tensor, ModelError> {
        let normed = coerr(rms_norm(core, &self.norm_weight, self.rms_eps))?;
        let act = if self.gate_sigmoid {
            coerr(z.sigmoid())?
        } else {
            coerr(z.silu())?
        };
        coerr(normed.mul(&act))
    }

    pub fn forward(
        &self,
        h: &Tensor,
        state: &mut GatedDeltaNetState,
        s: usize,
    ) -> Result<Tensor, ModelError> {
        if s == 1 {
            if let Some(r) = self.decode_step(h, state) {
                return r;
            }
        }
        let core = match self.core_on_device(h, state, s) {
            Some(Ok(core)) => core,
            Some(Err(e)) => return Err(e),
            None => self.core_host(h, state, s)?,
        };
        self.finish(h, &core, s)
    }

    /// Тот же прогон, но скан рвётся после `split` токенов и состояние на этой
    /// границе снимается. Спекулятивный шаг считает пару «токен + драфт» одним
    /// проходом, а откатывать должен только вторую позицию.
    pub fn forward_split(
        &self,
        h: &Tensor,
        state: &mut GatedDeltaNetState,
        s: usize,
        split: usize,
        pair_buf: Option<&(Tensor, Tensor)>,
    ) -> Result<(Tensor, GdnSnap), ModelError> {
        // Пара «токен + драфт» на декоде: два слитых шага вместо чанкового
        // скана (тот на двух токенах стоил ~1,4 мс на слой против ~0,05).
        if s == 2 && split == 1 && split_fused_on() && self.decode_step_ok() {
            return self.decode_pair(h, state, pair_buf);
        }
        let head = coerr(coerr(h.narrow(0, 0, split))?.contiguous())?;
        let tail = coerr(coerr(h.narrow(0, split, s - split))?.contiguous())?;
        let first = match self.core_on_device(&head, state, split) {
            Some(Ok(core)) => core,
            Some(Err(e)) => return Err(e),
            None => self.core_host(&head, state, split)?,
        };
        let snap = GdnSnap::take(state)?;
        let second = match self.core_on_device(&tail, state, s - split) {
            Some(Ok(core)) => core,
            Some(Err(e)) => return Err(e),
            None => self.core_host(&tail, state, s - split)?,
        };
        let core = coerr(Tensor::cat(&[&first, &second], 1))?;
        Ok((self.finish(h, &core, s)?, snap))
    }

    /// Шаг декода (один токен) слитым device-путём: conv-update + prep +
    /// gated delta rule + RmsNorm·sigmoid(z) — три ядра вместо чанкового
    /// скана на одном токене (~15 ядер и bmm по 64×128 на голову).
    /// `None` — путь неприменим (не CUDA, не F16), считаем как раньше.
    fn decode_step(
        &self,
        h: &Tensor,
        state: &mut GatedDeltaNetState,
    ) -> Option<Result<Tensor, ModelError>> {
        if !crate::norm::fused_on()
            || !matches!(self.device, Device::Cuda(_))
            || self.compute != DType::F16
            || self.conv_w_dev.is_none()
            || self.dk != self.dv
        {
            return None;
        }
        Some(self.decode_step_inner(h, state))
    }

    fn decode_step_ok(&self) -> bool {
        crate::norm::fused_on()
            && matches!(self.device, Device::Cuda(_))
            && self.compute == DType::F16
            && self.conv_w_dev.is_some()
            && self.dk == self.dv
    }

    /// Многотокенная спекулятивная верификация (`s >= 2`): проекции — одним
    /// GEMM на все `s` строк, рекурсия — `s` слитых шагов подряд со снимками
    /// состояния после каждой границы `1..s` (для отката к любому принятому
    /// префиксу). При `snap_bufs = Some(bufs)` снимки пишутся в фиксированные
    /// буферы (годится под CUDA-граф).
    pub fn forward_multi_snap(
        &self,
        h: &Tensor,
        state: &mut GatedDeltaNetState,
        s: usize,
        snap_bufs: Option<&[Option<(Tensor, Tensor)>]>,
    ) -> Result<(Tensor, Vec<GdnSnap>), ModelError> {
        if s >= 2 && split_fused_on() && self.decode_step_ok() {
            let (qkv, a, b, z) = stage("la:proj", || self.project(h))?;
            let row = |t: &Tensor, r: usize| -> Result<Tensor, ModelError> {
                coerr(coerr(t.narrow(0, r, 1))?.contiguous())
            };
            let mut cores: Vec<Tensor> = Vec::with_capacity(s);
            let mut snaps: Vec<GdnSnap> = Vec::with_capacity(s - 1);
            for r in 0..s {
                let c = self.core_step(&row(&qkv, r)?, &row(&a, r)?, &row(&b, r)?, &row(&z, r)?, state)?;
                cores.push(coerr(c.reshape(vec![1, self.value_dim]))?);
                if r + 1 < s {
                    let snap = match snap_bufs.and_then(|bs| bs.get(r)).and_then(|o| o.as_ref()) {
                        Some(buf) => GdnSnap::take_into(state, buf)?,
                        None => GdnSnap::take(state)?,
                    };
                    snaps.push(snap);
                }
            }
            let refs: Vec<&Tensor> = cores.iter().collect();
            let normed = coerr(Tensor::cat(&refs, 0))?;
            let out = stage("la:finish", || self.out_proj.forward(&normed))?;
            return Ok((out, snaps));
        }
        // Запасной путь (CPU или не-F16): по одному токену со снимками.
        let mut cores: Vec<Tensor> = Vec::with_capacity(s);
        let mut snaps: Vec<GdnSnap> = Vec::with_capacity(s - 1);
        for r in 0..s {
            let hr = coerr(coerr(h.narrow(0, r, 1))?.contiguous())?;
            let core = match self.core_on_device(&hr, state, 1) {
                Some(Ok(c)) => c,
                Some(Err(e)) => return Err(e),
                None => self.core_host(&hr, state, 1)?,
            };
            cores.push(core);
            if r + 1 < s {
                snaps.push(GdnSnap::take(state)?);
            }
        }
        let refs: Vec<&Tensor> = cores.iter().collect();
        let core = coerr(Tensor::cat(&refs, 1))?;
        Ok((self.finish(h, &core, s)?, snaps))
    }

    /// Пара «токен + драфт»: проекции — одним GEMV на обе строки (вес читается
    /// раз), рекурсия — два слитых шага подряд со снимком состояния между ними.
    /// Шаг декода этого слоя идёт слитым device-путём без хостовых веток:
    /// состояние уже на карте (годится под CUDA-граф, см. `seg_graph`).
    pub fn decode_ready(&self, state: &GatedDeltaNetState) -> bool {
        self.decode_step_ok() && split_fused_on() && state.conv_state_dev.is_some() && state.ssm_state_dev.is_some()
    }

    fn decode_pair(&self, h: &Tensor, state: &mut GatedDeltaNetState, pair_buf: Option<&(Tensor, Tensor)>) -> Result<(Tensor, GdnSnap), ModelError> {
        let (qkv, a, b, z) = stage("la:proj", || self.project(h))?;
        let row = |t: &Tensor, r: usize| -> Result<Tensor, ModelError> { coerr(coerr(t.narrow(0, r, 1))?.contiguous()) };
        let c0 = self.core_step(&row(&qkv, 0)?, &row(&a, 0)?, &row(&b, 0)?, &row(&z, 0)?, state)?;
        let snap = match pair_buf {
            Some(b) => GdnSnap::take_into(state, b)?,
            None => GdnSnap::take(state)?,
        };
        let c1 = self.core_step(&row(&qkv, 1)?, &row(&a, 1)?, &row(&b, 1)?, &row(&z, 1)?, state)?;
        let normed = coerr(Tensor::cat(&[&coerr(c0.reshape(vec![1, self.value_dim]))?, &coerr(c1.reshape(vec![1, self.value_dim]))?], 0))?;
        let out = stage("la:finish", || self.out_proj.forward(&normed))?;
        Ok((out, snap))
    }

    fn project(&self, h: &Tensor) -> Result<(Tensor, Tensor, Tensor, Tensor), ModelError> {
        let qkv = self.in_proj_qkv.forward(h)?;
        let a = coerr(self.in_proj_a.forward(h)?.to_dtype(DType::F16))?;
        let b = coerr(self.in_proj_b.forward(h)?.to_dtype(DType::F16))?;
        let z = coerr(self.in_proj_z.forward(h)?.to_dtype(DType::F16))?;
        Ok((qkv, a, b, z))
    }

    fn decode_step_inner(
        &self,
        h: &Tensor,
        state: &mut GatedDeltaNetState,
    ) -> Result<Tensor, ModelError> {
        let (qkv, a, b, z) = stage("la:proj", || self.project(h))?;
        let core = self.core_step(&qkv, &a, &b, &z, state)?;
        stage("la:finish", || {
            let normed = coerr(core.reshape(vec![1, self.value_dim]))?;
            self.out_proj.forward(&normed)
        })
    }

    /// Свёртка + gated delta rule + RmsNorm·gate для одной строки проекций.
    fn core_step(&self, qkv: &Tensor, a: &Tensor, b: &Tensor, z: &Tensor, state: &mut GatedDeltaNetState) -> Result<Tensor, ModelError> {
        let (dk, dv, h_v) = (self.dk, self.dv, self.num_v_heads);
        let (a, b, z) = (a.clone(), b.clone(), z.clone());
        let conv_w = self.conv_w_dev.as_ref().unwrap();
        let a_log = self.a_log_dev.as_ref().unwrap();
        let dt_bias = self.dt_bias_dev.as_ref().unwrap();
        if state.conv_state_dev.is_none() {
            let cs = coerr(coerr(Tensor::from_vec(
                state.conv_state.clone(),
                vec![self.conv_k - 1, self.conv_dim],
                self.device,
            ))?
            .to_dtype(self.compute))?;
            state.conv_state_dev = Some(cs);
        }
        if state.ssm_state_dev.is_none() {
            let ss = coerr(Tensor::from_vec(
                state.ssm_state.clone(),
                vec![h_v, dk, dv],
                self.device,
            ))?;
            state.ssm_state_dev = Some(ss);
        }
        let out = stage("la:scan", || -> Result<_, ModelError> {
            let cs = state.conv_state_dev.as_mut().unwrap();
            let ss = state.ssm_state_dev.as_mut().unwrap();
            coerr(qkv.linear_attn_decode_step(
                conv_w,
                &a,
                &b,
                dt_bias,
                a_log,
                &z,
                &self.norm_weight,
                cs,
                ss,
                self.num_k_heads,
                h_v,
                dk,
                dv,
                self.conv_k,
                self.q_scale,
                self.rms_eps,
                self.gate_sigmoid,
            ))
        })?;
        Ok(out)
    }

    fn finish(&self, h: &Tensor, core: &Tensor, s: usize) -> Result<Tensor, ModelError> {
        stage("la:finish", || self.finish_inner(h, core, s))
    }

    fn finish_inner(&self, h: &Tensor, core: &Tensor, s: usize) -> Result<Tensor, ModelError> {
        let z = coerr(self
            .in_proj_z
            .forward(h)?
            .reshape(vec![1, s, self.num_v_heads, self.dv]))?;
        let normed = self.gate(core, &z)?;
        let normed = coerr(normed.reshape(vec![s, self.value_dim]))?;
        self.out_proj.forward(&normed)
    }

    /// CUDA-путь, если он применим к этой длине чанка: фьюз
    /// `conv1d + prep + chunk_gated_delta_rule` требует кратности чанку скана,
    /// иначе считаем host-цепочкой.
    fn core_on_device(
        &self,
        h: &Tensor,
        state: &mut GatedDeltaNetState,
        s: usize,
    ) -> Option<Result<Tensor, ModelError>> {
        if !matches!(self.device, Device::Cuda(_)) || self.conv_w_dev.is_none() {
            return None;
        }
        match self.core_device(h, state, s) {
            Ok(core) => Some(Ok(core)),
            Err(ModelError::Forward(msg)) if unsupported(&msg) => {
                state.conv_state_dev = None;
                state.ssm_state_dev = None;
                None
            }
            Err(e) => Some(Err(e)),
        }
    }

    fn core_host(
        &self,
        h: &Tensor,
        state: &mut GatedDeltaNetState,
        s: usize,
    ) -> Result<Tensor, ModelError> {
        let (dk, dv, h_v, h_k) = (self.dk, self.dv, self.num_v_heads, self.num_k_heads);
        let group = h_v / h_k;
        let qkv = self.in_proj_qkv.forward(h)?;
        let qkv_v = host_vec(&qkv)?;
        let mut conv_out = causal_conv1d_stateful(
            &mut state.conv_state,
            &qkv_v,
            &self.conv_w,
            s,
            self.conv_dim,
            self.conv_k,
        );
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
                let row = t * self.conv_dim;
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
            &mut state.ssm_state,
            &qe,
            &ke,
            &vv,
            &g,
            &beta,
            h_v,
            s,
            dk,
            dv,
            self.q_scale,
        );
        let mut shaped = vec![0.0f32; s * h_v * dv];
        for hi in 0..h_v {
            for t in 0..s {
                let src = (hi * s + t) * dv;
                let dst = (t * h_v + hi) * dv;
                shaped[dst..dst + dv].copy_from_slice(&core[src..src + dv]);
            }
        }
        coerr(coerr(Tensor::from_vec(shaped, vec![1, s, h_v, dv], self.device))?.to_dtype(self.compute))
    }

    fn core_device(
        &self,
        h: &Tensor,
        state: &mut GatedDeltaNetState,
        s: usize,
    ) -> Result<Tensor, ModelError> {
        let (dk, dv, h_v) = (self.dk, self.dv, self.num_v_heads);
        let (qkv, a, b) = stage("la:proj", || -> Result<_, ModelError> {
            let qkv = self.in_proj_qkv.forward(h)?;
            let qkv = coerr(qkv.reshape(vec![1, s, self.conv_dim]))?;
            let a = coerr(self.in_proj_a.forward(h)?.to_dtype(DType::F16))?;
            let b = coerr(self.in_proj_b.forward(h)?.to_dtype(DType::F16))?;
            Ok((qkv, a, b))
        })?;
        let conv_w = self.conv_w_dev.as_ref().unwrap();
        let a_log = self.a_log_dev.as_ref().unwrap();
        let dt_bias = self.dt_bias_dev.as_ref().unwrap();

        if state.conv_state_dev.is_none() {
            let cs = coerr(coerr(Tensor::from_vec(
                state.conv_state.clone(),
                vec![self.conv_k - 1, self.conv_dim],
                self.device,
            ))?
            .to_dtype(self.compute))?;
            state.conv_state_dev = Some(cs);
        }
        if state.ssm_state_dev.is_none() {
            let ss = coerr(Tensor::from_vec(
                state.ssm_state.clone(),
                vec![h_v, dk, dv],
                self.device,
            ))?;
            state.ssm_state_dev = Some(ss);
        }
        let conv_w_c;
        let conv_w = if conv_w.dtype() == self.compute {
            conv_w
        } else {
            conv_w_c = coerr(conv_w.to_dtype(self.compute))?;
            &conv_w_c
        };
        let out = stage("la:scan", || -> Result<_, ModelError> {
            let cs = state.conv_state_dev.as_mut().unwrap();
            let ss = state.ssm_state_dev.as_mut().unwrap();
            coerr(qkv.linear_attn_chunk_prefill(
                conv_w,
                &a,
                &b,
                dt_bias,
                a_log,
                cs,
                ss,
                self.num_k_heads,
                h_v,
                dk,
                dv,
                self.conv_k,
                scan_chunk(s),
                self.q_scale,
                true,
            ))
        })?;
        stage("la:post", || {
            coerr(coerr(coerr(coerr(out.transpose(0, 1))?.contiguous())?
                .reshape(vec![1, s, h_v, dv]))?
                .to_dtype(self.compute))
        })
    }
}

fn unsupported(msg: &str) -> bool {
    let m = msg.to_lowercase();
    m.contains("unsupported") || m.contains("не поддерж") || m.contains("chunk")
}

fn host_vec(t: &Tensor) -> Result<Vec<f32>, ModelError> {
    t.to_device(Device::Cpu)
        .and_then(|x| x.to_dtype(DType::F32))
        .and_then(|x| x.flatten_all())
        .and_then(|x| x.to_vec1::<f32>())
        .map_err(|e| ModelError::Forward(e.to_string()))
}

/// Пара спекулятивного шага двумя слитыми шагами GDN (`SYN_QWEN4EXP_SPLIT_FUSED=0` — прежний скан).
fn split_fused_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SYN_QWEN4EXP_SPLIT_FUSED").as_deref() != Ok("0"))
}
