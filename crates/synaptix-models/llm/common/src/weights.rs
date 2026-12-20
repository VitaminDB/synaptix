use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::quant::QuantWeight;
use synaptix_core::tensor::Tensor;
use synaptix_nn::linear::Linear;

use crate::model::ModelError;

pub trait RowSource: Send + Sync {
    fn width(&self) -> usize;
    fn rows(&self, ids: &[u32], out: &mut [f32]) -> Result<(), ModelError>;
}

pub trait WeightSource {
    /// Имя тензора (или префикса блока) в самом источнике: модель адресует
    /// веса логическими именами, а источник может хранить их под другими
    /// (у гибрида Qwen3.5 — `model.language_model.…` вместо `model.…`).
    /// Нужен там, где имя уходит наружу — ключи калибровки квантования.
    fn source_key(&self, key: &str) -> String {
        key.to_string()
    }

    /// Клон загрузчика квантованного бандла (тот же mmap): эксперты MoE в
    /// режиме RAM тогда читаются лениво срезом стопки, через закреплённое
    /// зеркало ([`crate::expert_mirror`]), а не держатся копией в обычной RAM.
    fn bundle_loader(&self) -> Option<synaptix_io::weights::syn_bundle::SynBundleLoader> {
        None
    }

    fn rows(&self, _key: &str) -> Option<Result<std::sync::Arc<dyn RowSource>, ModelError>> {
        None
    }

    fn tensor(&self, key: &str, device: Device, dtype: DType) -> Result<Tensor, ModelError>;
    fn contains(&self, key: &str) -> bool;

    /// Готовый квант-вес, если он лежит в источнике уже упакованным
    /// (бандл собран с `syn-quant-v1`).
    ///
    /// `None` — источник хранит плотные веса, работает обычный путь:
    /// прочитать F16 и посчитать квант на GPU. `Some(Err(_))` — вес
    /// квантован, но прочитать его не удалось; свалиться на плотный путь
    /// нельзя, плотной копии в таком бандле нет.
    ///
    /// Реализация по умолчанию отвечает `None`, поэтому источники, которые
    /// про квант ничего не знают, продолжают работать как раньше.
    fn quant(&self, _key: &str, _device: Device) -> Option<Result<QuantWeight, ModelError>> {
        None
    }

    /// Стопка квантованных матриц `[E, N, K]` — так лежат веса экспертов
    /// MoE: один блоб на все `E` матриц, в бандле он не разбит по экспертам.
    /// Возвращается по одному [`QuantWeight`] на эксперта в порядке ведущей
    /// оси; обычная матрица `[N, K]` — стопка из одного элемента.
    ///
    /// `None` — вес не квантован (обычный путь: прочитать плотную стопку и
    /// нарезать её самому).
    fn quant_stack(
        &self,
        _key: &str,
        _device: Device,
    ) -> Option<Result<Vec<QuantWeight>, ModelError>> {
        None
    }
}

/// Нативный BF16-путь квант-проекций (без cast'ов через F16). `SYN_QLINEAR_BF16=0`
/// возвращает прежний обход — для A/B-сравнений нумерики.
fn bf16_native_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SYN_QLINEAR_BF16").as_deref() != Ok("0"))
}

pub enum QLinear {
    Dense(Linear),
    Quant(QuantWeight),
    /// Квант-вес в повёрнутом базисе Адамара (`W_f = W · D · H`, PrismML Bonsai):
    /// вход `x` перед умножением преобразуется `H · (D · x)`.
    Hadamard {
        weight: QuantWeight,
        block_size: usize,
        signs: Option<Tensor>,
    },
}

impl QLinear {
    /// `quant_dtype` задаёт схему кванта веса: NVFP4 (требует N%64==0,K%64==0),
    /// MXFP8 (требует K%32==0), SQ1…SQ8 (K%32==0), либо любой неквантованный dtype → плотный Linear
    /// (вес кастуется в `compute`). Если форма не подходит под выбранную схему —
    /// тихий fallback в Dense (тот же путь, что был у NVFP4 с неподходящими N/K).
    pub fn build(weight: Tensor, quant_dtype: DType, compute: DType) -> Result<Self, ModelError> {
        let n = weight.dims()[0];
        let k = weight.dims()[1];
        let quant = match quant_dtype {
            DType::NVFP4 if n % 64 == 0 && k % 64 == 0 => Some(
                weight
                    .quantize_to_nvfp4()
                    .map_err(|e| ModelError::Build(format!("quantize_to_nvfp4: {e}")))?,
            ),
            DType::MXFP8 if k % 32 == 0 => Some(
                weight
                    .quantize_to_mxfp8()
                    .map_err(|e| ModelError::Build(format!("quantize_to_mxfp8: {e}")))?,
            ),
            DType::Sq { bits } if k % 32 == 0 => Some(
                weight
                    .quantize_to_sq(bits)
                    .map_err(|e| ModelError::Build(format!("quantize_to_sq{bits}: {e}")))?,
            ),
            _ => None,
        };
        if let Some(qw) = quant {
            Ok(QLinear::Quant(qw))
        } else {
            let w = if weight.dtype() == compute {
                weight
            } else {
                weight.to_dtype(compute).map_err(|e| ModelError::Build(e.to_string()))?
            };
            Ok(QLinear::Dense(
                Linear::new(w, None).map_err(|e| ModelError::Build(e.to_string()))?,
            ))
        }
    }

    /// NVFP4-Quant ли вес — можно ли использовать prequant-путь (общая квант-активация).
    pub fn is_nvfp4(&self) -> bool {
        matches!(self, QLinear::Quant(w) if w.dtype() == DType::NVFP4)
    }

    /// Формат квант-веса (NVFP4|MXFP8), `None` для Dense — выбор формата
    /// prequant-пары на call-site.
    pub fn quant_dtype(&self) -> Option<DType> {
        match self {
            QLinear::Quant(w) => Some(w.dtype()),
            QLinear::Hadamard { weight, .. } => Some(weight.dtype()),
            QLinear::Dense(_) => None,
        }
    }

    /// GEMM/GEMV из УЖЕ квантованной активации (`packed`/`scales` от
    /// `Tensor::{nvfp4,mxfp8}_quantize_act` / fused norm-quant, посчитанной 1×
    /// для общего `h`; формат пары = формат веса). Для Dense — `Unsupported`
    /// (caller падает в [`Self::forward`]). `m` строк.
    pub fn forward_prequant(
        &self,
        packed: &Tensor,
        scales: &Tensor,
        m: usize,
        out_dt: DType,
    ) -> Result<Tensor, ModelError> {
        match self {
            QLinear::Quant(w) if matches!(w.dtype(), DType::NVFP4 | DType::MXFP8 | DType::MXFP6) => packed
                .linear_quant_prequant(scales, w, m, out_dt)
                .map_err(|e| ModelError::Forward(e.to_string())),
            QLinear::Hadamard { weight, .. }
                if weight.dtype() == DType::Ggml(synaptix_core::quant::GgmlType::Ptq1_0) =>
            {
                packed
                    .linear_quant_prequant(scales, weight, m, out_dt)
                    .map_err(|e| ModelError::Forward(e.to_string()))
            }
            _ => Err(ModelError::Forward("forward_prequant: unsupported weight dtype".into())),
        }
    }

    pub fn forward_prequant_scaled(
        &self,
        packed: &Tensor,
        scales: &Tensor,
        row_scale: Option<&Tensor>,
        m: usize,
        out_dt: DType,
    ) -> Result<Tensor, ModelError> {
        match self {
            QLinear::Quant(w) if matches!(w.dtype(), DType::NVFP4 | DType::MXFP8 | DType::MXFP6) => packed
                .linear_quant_prequant_scaled(scales, row_scale, w, m, out_dt)
                .map_err(|e| ModelError::Forward(e.to_string())),
            _ => Err(ModelError::Forward("forward_prequant_scaled: unsupported weight dtype".into())),
        }
    }

    pub fn forward_many(x: &Tensor, ls: &[&QLinear]) -> Result<Vec<Tensor>, ModelError> {
        let dt = x.dtype();
        let k = *x.dims().last().unwrap_or(&0);
        let m = if k > 0 { x.numel() / k } else { 0 };
        let all_w4a16 = ls.len() >= 2
            && ls.len() <= 3
            && m >= 1
            && m <= 16
            && dt == DType::BF16
            && ls.iter().all(|l| {
                l.quant_weight().is_some_and(|w| w.dtype() == DType::NVFP4 && w.is_a16())
                    && !l.has_lora()
            });
        if all_w4a16 {
            let ws: Vec<&synaptix_core::tensor::quant::QuantWeight> =
                ls.iter().filter_map(|l| l.quant_weight()).collect();
            if let Ok(ys) = x.linear_quant_w4a16_grouped(&ws) {
                let lead = &x.dims()[..x.rank() - 1];
                let mut out = Vec::with_capacity(ys.len());
                for y in ys {
                    let mut shape = lead.to_vec();
                    shape.push(y.dims()[y.rank() - 1]);
                    out.push(y.reshape(shape).map_err(|e| ModelError::Forward(e.to_string()))?);
                }
                return Ok(out);
            }
        }
        let all_nvfp4_prescale = ls.len() > 1
            && m > 0
            && dt == DType::BF16
            && ls.iter().all(|l| {
                l.quant_weight().is_some_and(|w| w.dtype() == DType::NVFP4 && w.has_global() && !w.is_a16())
                    && !l.has_lora()
            });
        if all_nvfp4_prescale {
            if let Ok((p, s, rs)) = x.nvfp4_prescale_quant(2688.0) {
                let lead = &x.dims()[..x.rank() - 1];
                let mut out = Vec::with_capacity(ls.len());
                for l in ls {
                    match l.forward_prequant_scaled(&p, &s, Some(&rs), m, dt) {
                        Ok(y) => {
                            let mut shape = lead.to_vec();
                            shape.push(y.dims()[y.rank() - 1]);
                            out.push(y.reshape(shape).map_err(|e| ModelError::Forward(e.to_string()))?);
                        }
                        Err(_) => out.push(l.forward(x)?),
                    }
                }
                return Ok(out);
            }
        }
        let all_mx = ls.len() > 1
            && m > 4
            && dt == DType::BF16
            && ls.iter().all(|l| matches!(l.quant_dtype(), Some(DType::MXFP8 | DType::MXFP6)) && !l.has_lora());
        if all_mx {
            if let Ok((p, s)) = x.mxfp8_quantize_act() {
                let mut out = Vec::with_capacity(ls.len());
                for l in ls {
                    match l.forward_prequant(&p, &s, m, dt) {
                        Ok(y) => out.push(y),
                        Err(_) => out.push(l.forward(x)?),
                    }
                }
                return Ok(out);
            }
        }
        if ls.len() > 1 {
            if let Some((bs, signs)) = ls[0].hadamard_spec() {
                if ls.iter().all(|l| l.hadamard_spec().is_some_and(|(b, _)| b == bs)) {
                    if let Ok(xh) = x.hadamard_block(signs, bs, false) {
                        let all_ptq = m > 8
                            && matches!(dt, DType::F16 | DType::BF16)
                            && ls.iter().all(|l| {
                                l.quant_dtype() == Some(DType::Ggml(synaptix_core::quant::GgmlType::Ptq1_0))
                                    && !l.has_lora()
                            });
                        if all_ptq {
                            if let Ok((p, s)) = xh.mxfp8_quantize_act() {
                                let lead = &x.dims()[..x.rank() - 1];
                                let mut out = Vec::with_capacity(ls.len());
                                for l in ls {
                                    match l.forward_prequant(&p, &s, m, dt) {
                                        Ok(y) => {
                                            let mut shape = lead.to_vec();
                                            shape.push(y.dims()[y.rank() - 1]);
                                            out.push(y.reshape(shape).map_err(|e| ModelError::Forward(e.to_string()))?);
                                        }
                                        Err(_) => out.push(l.forward_pre_hadamard(&xh, x)?),
                                    }
                                }
                                return Ok(out);
                            }
                        }
                        return ls.iter().map(|l| l.forward_pre_hadamard(&xh, x)).collect();
                    }
                }
            }
        }
        ls.iter().map(|l| l.forward(x)).collect()
    }

    /// Параметры поворота Адамара, если проекция в повёрнутом базисе (PrismML Bonsai).
    pub fn hadamard_spec(&self) -> Option<(usize, Option<&Tensor>)> {
        match self {
            QLinear::Hadamard { block_size, signs, .. } => Some((*block_size, signs.as_ref())),
            _ => None,
        }
    }

    /// Проекция от УЖЕ повёрнутой активации `xh` (без повторного `hadamard_block`).
    pub fn forward_pre_hadamard(&self, xh: &Tensor, orig_x: &Tensor) -> Result<Tensor, ModelError> {
        let y = match self {
            QLinear::Hadamard { weight, .. } => Self::forward_quant(xh, weight)?,
            _ => return self.forward(orig_x),
        };
        crate::model::lora::apply(self, orig_x, y).map_err(|e| ModelError::Forward(format!("LoRA: {e}")))
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor, ModelError> {
        let y = self.forward_base(x)?;
        crate::model::lora::apply(self, x, y).map_err(|e| ModelError::Forward(format!("LoRA: {e}")))
    }

    pub fn forward_f32(&self, x: &Tensor) -> Result<Tensor, ModelError> {
        if self.has_lora() {
            return self.forward(x)?.to_dtype(DType::F32).map_err(|e| ModelError::Forward(e.to_string()));
        }
        match self {
            QLinear::Dense(l) if l.bias().is_none() => {
                x.linear_f32(&l.weight()).map_err(|e| ModelError::Forward(e.to_string()))
            }
            QLinear::Quant(w) => {
                x.linear_quant_f32(w).map_err(|e| ModelError::Forward(e.to_string()))
            }
            _ => self.forward(x)?.to_dtype(DType::F32).map_err(|e| ModelError::Forward(e.to_string())),
        }
    }

    pub fn forward_f32_into(&self, x: &Tensor, out: &mut Tensor) -> Result<(), ModelError> {
        if self.has_lora() {
            return Err(ModelError::Forward("forward_f32_into: LoRA unsupported".into()));
        }
        match self {
            QLinear::Dense(l) if l.bias().is_none() => {
                x.linear_f32_into(&l.weight(), out).map_err(|e| ModelError::Forward(e.to_string()))
            }
            QLinear::Quant(w) => {
                x.linear_quant_f32_into(w, out).map_err(|e| ModelError::Forward(e.to_string()))
            }
            _ => Err(ModelError::Forward("forward_f32_into: unsupported QLinear variant".into())),
        }
    }

    /// Есть ли у проекции включённый адаптер LoRA.
    pub fn has_lora(&self) -> bool {
        crate::model::lora::has(self)
    }

    fn forward_quant(x: &Tensor, w: &QuantWeight) -> Result<Tensor, ModelError> {
        let in_dt = x.dtype();
        if in_dt == DType::F16 {
            return x.linear_quant(w).map_err(|e| ModelError::Forward(e.to_string()));
        }
        if in_dt == DType::BF16 && w.dtype() == DType::NVFP4 && w.has_global() && !w.is_a16() && x.device().is_cuda() {
            let k = *x.dims().last().unwrap_or(&0);
            if k > 0 {
                let m = x.numel() / k;
                if let Ok((p, sc, rs)) = x.nvfp4_prescale_quant(2688.0) {
                    if let Ok(y) = p.linear_quant_prequant_scaled(&sc, Some(&rs), w, m, DType::BF16) {
                        let mut dims = x.dims().to_vec();
                        *dims.last_mut().unwrap() = w.n();
                        return y.reshape(dims).map_err(|e| ModelError::Forward(e.to_string()));
                    }
                }
            }
        }
        if (in_dt == DType::BF16 && bf16_native_on()) || in_dt == DType::F32 {
            match x.linear_quant(w) {
                Ok(y) => return Ok(y),
                Err(synaptix_core::error::SynaptixError::Unsupported(_)) => {}
                Err(e) => return Err(ModelError::Forward(e.to_string())),
            }
        }
        let xf = x.to_dtype(DType::F16).map_err(|e| ModelError::Forward(e.to_string()))?;
        let yf = xf.linear_quant(w).map_err(|e| ModelError::Forward(e.to_string()))?;
        yf.to_dtype(in_dt).map_err(|e| ModelError::Forward(e.to_string()))
    }

    fn forward_base(&self, x: &Tensor) -> Result<Tensor, ModelError> {
        match self {
            QLinear::Dense(l) => {
                use synaptix_nn::module::Module;
                l.forward(x).map_err(|e| ModelError::Forward(e.to_string()))
            }
            QLinear::Quant(w) => Self::forward_quant(x, w),
            QLinear::Hadamard { weight, block_size, signs } => {
                let xh = x
                    .hadamard_block(signs.as_ref(), *block_size, false)
                    .map_err(|e| ModelError::Forward(format!("hadamard: {e}")))?;
                Self::forward_quant(&xh, weight)
            }
        }
    }

    /// Квант-вес, если он квантованный: нужен батчевому GEMV, который считает
    /// несколько экспертов одним запуском.
    pub fn quant_weight(&self) -> Option<&QuantWeight> {
        match self {
            QLinear::Quant(w) | QLinear::Hadamard { weight: w, .. } => Some(w),
            QLinear::Dense(_) => None,
        }
    }

    /// Сколько байт весов занимает — для учёта в кэше резидентных экспертов
    /// MoE (квант считается по упакованной раскладке, плотный — по dtype).
    pub fn bytes(&self) -> usize {
        match self {
            QLinear::Dense(l) => {
                let w = l.weight();
                w.dtype().bytes_for_numel(w.numel())
                    + l.bias().map_or(0, |b| b.dtype().bytes_for_numel(b.numel()))
            }
            QLinear::Quant(w) | QLinear::Hadamard { weight: w, .. } => {
                // У NVFP4 первое умножение строит перемешанную копию и тут же
                // освобождает исходную, так что постоянный размер — один
                // packed плюс масштабы; двойной вес держится лишь мгновение.
                let numel = w.n() * w.k();
                w.dtype().bytes_for_numel(numel) + numel / 16
            }
        }
    }

    /// Перенос весов на устройство (host-stream блоков: CPU-резидент → GPU по
    /// требованию в forward, как DiT-блоки LTX).
    pub fn to_device(&self, dev: Device) -> Result<Self, ModelError> {
        Ok(match self {
            QLinear::Dense(l) => {
                let w = l.weight().to_device(dev).map_err(|e| ModelError::Load(e.to_string()))?;
                let b = match l.bias() {
                    Some(b) => Some(b.to_device(dev).map_err(|e| ModelError::Load(e.to_string()))?),
                    None => None,
                };
                QLinear::Dense(Linear::new(w, b).map_err(|e| ModelError::Load(e.to_string()))?)
            }
            QLinear::Quant(w) => QLinear::Quant(
                w.to_device(dev).map_err(|e| ModelError::Load(e.to_string()))?,
            ),
            QLinear::Hadamard { weight, block_size, signs } => QLinear::Hadamard {
                weight: weight.to_device(dev).map_err(|e| ModelError::Load(e.to_string()))?,
                block_size: *block_size,
                signs: match signs {
                    Some(s) => Some(s.to_device(dev).map_err(|e| ModelError::Load(e.to_string()))?),
                    None => None,
                },
            },
        })
    }
}
